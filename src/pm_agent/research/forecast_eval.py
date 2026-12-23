"""Offline scoring of model forecasts against simple baselines. The agent uses
only its volatility formulas, to record them (``vol_log``).

A model runs elsewhere (its own environment) and writes a CSV ``date,symbol,value``: the
forecast made after the close of ``date``. ``value`` is annualised volatility over the
next ``h`` sessions (``vol``) or any score where higher is better (``rank``). Nothing here
loads model code or weights.

Guards: forecasts dated on or before the model's training cutoff are refused; every model
is scored on the same rows; baselines use data up to the forecast date only; confidence
intervals resample blocks of dates, because ``h``-day targets overlap.

    python -m pm_agent.research.forecast_eval sample ARCHIVE.zip
    python -m pm_agent.research.forecast_eval vol CLOSES.csv --cutoff 2025-01-15 m=F.csv
    python -m pm_agent.research.forecast_eval rank OPENS.csv --cutoff 2025-01-15 m=F.csv

CLOSES/OPENS: first column the date, then one split-adjusted column per symbol.
"""

import argparse
import io
import sys
import zipfile
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

YEAR = 252
MIN_NAMES = 5  # fewest symbols on a date for a rank correlation
_MIN_FIT = 40  # fewest pooled rows before the HAR baseline forecasts
_SAMPLE = {"SPX": {}, "SPY": {}, "TSLA": {date(2022, 8, 25): 3.0}, "KO": {}}


# -- inputs ----------------------------------------------------------------------------

def read_forecasts(path: Path) -> pd.DataFrame:
    """Long CSV to a date x symbol frame. ValueError on duplicates or non-finite values."""
    df = pd.read_csv(path, parse_dates=["date"])
    if df.duplicated(["date", "symbol"]).any():
        raise ValueError(f"{path}: duplicate date and symbol")
    if not np.isfinite(df["value"].astype(float)).all():
        raise ValueError(f"{path}: values must be finite")
    return df.pivot(index="date", columns="symbol", values="value")


def require_after_cutoff(f: pd.DataFrame, cutoff: date) -> None:
    """ValueError if any forecast is dated on or before the model's training cutoff."""
    if len(f) and f.index.min() <= pd.Timestamp(cutoff):
        raise ValueError(f"forecasts from {f.index.min().date()} are not after the "
                         f"training cutoff {cutoff}")


def split_adjust(close: pd.Series, splits: Mapping[date, float]) -> pd.Series:
    """Prices before each split date divided by its ratio."""
    out = close.astype(float).copy()
    for day, ratio in splits.items():
        out[out.index < pd.Timestamp(day)] /= ratio
    return out


def atm_iv(chain: pd.DataFrame, today: date, days: int = 30) -> float | None:
    """Mean IV of the options at the expiry nearest ``days`` out and the strike nearest
    spot, or None."""
    ch = chain[chain["iv"] > 0]
    if ch.empty:
        return None
    out = (pd.to_datetime(ch["expiration"]) - pd.Timestamp(today)).dt.days
    dist = (out - days).abs()
    ch = ch[dist == dist.min()]
    gap = (ch["strike"] - ch["underlying_close"]).abs()
    return float(ch.loc[gap == gap.min(), "iv"].mean())


# -- volatility ------------------------------------------------------------------------

def _sq(closes: pd.DataFrame) -> pd.DataFrame:
    return np.log(closes.astype(float)).diff() ** 2


def realized_vol(closes: pd.DataFrame, h: int) -> pd.DataFrame:
    """Annualised realised volatility of the ``h`` returns after each date (the target)."""
    return np.sqrt(_sq(closes).rolling(h).mean().shift(-h) * YEAR)


def trailing(closes: pd.DataFrame, h: int) -> pd.DataFrame:
    """Realised volatility of the last 20 returns (what ``technicals.snapshot`` shows,
    without the mean subtracted)."""
    return np.sqrt(_sq(closes).rolling(20).mean() * YEAR)


def ewma(closes: pd.DataFrame, h: int) -> pd.DataFrame:
    """RiskMetrics volatility, decay 0.94."""
    return np.sqrt(_sq(closes).ewm(alpha=0.06, min_periods=20).mean() * YEAR)


def har(closes: pd.DataFrame, h: int, corrected: bool = False,
        lags: tuple[int, ...] = (5, 22), last_only: bool = False) -> pd.DataFrame:
    """Log volatility regressed on its 5- and 22-day values (``lags``), pooled over symbols
    and refit each date on targets already complete by that date. ``corrected`` returns the square
    root of the expected variance of the fitted lognormal instead of the median.
    ``last_only`` forecasts the last date alone; the other rows stay empty."""
    sq = _sq(closes)

    def log_vol(x: pd.DataFrame) -> pd.DataFrame:
        return np.log(x.where(x > 0)) / 2

    xs = np.stack([log_vol(sq.rolling(n).mean()).to_numpy() for n in lags])
    y = log_vol(sq.rolling(h).mean().shift(-h)).to_numpy()
    out = np.full(y.shape, np.nan)
    for t in range(len(closes) - 1 if last_only else 0, len(closes)):
        past = max(0, t - h + 1)
        a, c = xs[:, :past].reshape(len(lags), -1), y[:past].ravel()
        ok = np.isfinite(a).all(axis=0) & np.isfinite(c)
        if ok.sum() < _MIN_FIT:
            continue
        design = np.column_stack([np.ones(ok.sum()), a[:, ok].T])
        beta, *_ = np.linalg.lstsq(design, c[ok], rcond=None)
        lift = (c[ok] - design @ beta).var() if corrected else 0.0
        out[t] = np.exp(beta[0] + beta[1:] @ xs[:, t] + lift) * np.sqrt(YEAR)
    return pd.DataFrame(out, index=closes.index, columns=closes.columns)


def log_har(closes: pd.DataFrame, h: int) -> pd.DataFrame:
    """``har`` with the lognormal correction: the harder baseline, since QLIKE rewards
    forecasting the mean variance."""
    return har(closes, h, corrected=True)


def log_har_year(closes: pd.DataFrame, h: int) -> pd.DataFrame:
    """``log_har`` plus a 250-day term, which carries each symbol's own long-run level."""
    return har(closes, h, corrected=True, lags=(5, 22, 250))


BASELINES = {"trailing": trailing, "ewma": ewma, "har": har, "log_har": log_har}
# Needs a year of history more than the others, so it is not scored by default.
EXTRA_BASELINES = {"log_har_year": log_har_year}


def qlike(realized, forecast):
    """Variance loss, 0 when perfect. Under-forecasting costs more than over-forecasting."""
    r = np.square(realized) / np.square(forecast)
    return r - np.log(r) - 1


def block_rows(dates: pd.DatetimeIndex, sessions: pd.DatetimeIndex, h: int) -> int:
    """Rows of ``dates`` that span ``2 * h`` sessions: the resampling block. Forecasts made
    weekly need five times fewer rows than daily ones."""
    if len(dates) < 2:
        return 1
    gap = float(np.median(np.diff(sessions.get_indexer(dates))))
    return max(1, round(2 * h / gap))


def _block_ci(x: np.ndarray, block: int, n: int = 2000) -> tuple[float, float]:
    """95% interval of the mean, resampling circular blocks of consecutive dates."""
    rng = np.random.default_rng(0)
    block = min(block, len(x))
    starts = rng.integers(0, len(x), (n, -(-len(x) // block)))
    idx = (starts[..., None] + np.arange(block)).reshape(n, -1)[:, :len(x)] % len(x)
    lo, hi = np.quantile(x[idx].mean(axis=1), [0.025, 0.975])
    return float(lo), float(hi)


def score_vol(closes: pd.DataFrame, forecasts: Mapping[str, pd.DataFrame], h: int,
              baseline: str) -> pd.DataFrame:
    """Per model on the rows all models share: QLIKE, mean absolute error and bias in
    volatility points, and the QLIKE difference to ``baseline`` with its 95% interval
    (below 0: better than the baseline)."""
    rv = realized_vol(closes, h)
    f = {k: v.reindex(index=rv.index, columns=rv.columns) for k, v in forecasts.items()}
    ok = rv > 0
    for v in f.values():
        ok &= v > 0
    if not ok.to_numpy().any():
        raise ValueError("no common rows to score")
    loss = {k: qlike(rv, v).where(ok) for k, v in f.items()}
    rows = {}
    for k, v in f.items():
        err = ((v - rv) * 100).where(ok).stack().dropna()
        d = (loss[k] - loss[baseline]).mean(axis=1).dropna()
        lo, hi = _block_ci(d.to_numpy(), block_rows(d.index, closes.index, h))
        rows[k] = {"n": len(err), "dates": len(d), "qlike": loss[k].stack().dropna().mean(),
                   "mae_pts": err.abs().mean(), "bias_pts": err.mean(),
                   "diff": d.mean(), "diff_lo": lo, "diff_hi": hi}
    return pd.DataFrame(rows).T.astype({"n": int, "dates": int})


# -- ranking ---------------------------------------------------------------------------

def forward_open_return(opens: pd.DataFrame, h: int) -> pd.DataFrame:
    """Return from the next session's open, held ``h`` sessions."""
    return opens.shift(-1 - h) / opens.shift(-1) - 1


def common(models: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Every model masked to the dates and symbols that all of them scored."""
    frames = list(models.values())
    index, cols = frames[0].index, frames[0].columns
    for f in frames[1:]:
        index, cols = index.intersection(f.index), cols.intersection(f.columns)
    ok = pd.DataFrame(True, index=index, columns=cols)
    for f in frames:
        ok &= f.loc[index, cols].notna()
    return {k: f.loc[index, cols].where(ok) for k, f in models.items()}


def rank_ic(score: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """Spearman correlation of score and forward return on each date."""
    fwd = fwd.reindex(index=score.index, columns=score.columns)
    ok = score.notna() & fwd.notna()
    ok = ok[ok.sum(axis=1) >= MIN_NAMES]
    a = score.loc[ok.index].where(ok).rank(axis=1)
    b = fwd.loc[ok.index].where(ok).rank(axis=1)
    return a.corrwith(b, axis=1).dropna()


def top_k(score: pd.DataFrame, fwd: pd.DataFrame, k: int, h: int,
          cost_bps: float) -> pd.DataFrame:
    """Equal-weight the ``k`` best names on the first scored date at least ``h`` sessions
    after the last one, paying ``cost_bps`` per unit of weight traded. ``excess`` is net of
    the average scored name, which trades free. ``fwd`` has one row per session."""
    fwd = fwd.reindex(columns=score.columns)
    held = pd.Series(0.0, index=score.columns)
    rows = {}
    free = 0  # position of the first session the book can be changed again
    for t in score.index.intersection(fwd.index):
        pos = fwd.index.get_loc(t)
        if pos < free:
            continue
        r = fwd.loc[t].dropna()
        s = score.loc[t].reindex(r.index).dropna()
        if len(s) < k:
            continue
        w = pd.Series(0.0, index=score.columns)
        w[s.nlargest(k).index] = 1 / k
        net = float((w[r.index] * r).sum()) - (w - held).abs().sum() * cost_bps / 1e4
        rows[t] = {"net": net, "excess": net - float(r[s.index].mean())}
        held, free = w, pos + h
    return pd.DataFrame.from_dict(rows, orient="index", columns=["net", "excess"])


# -- command line ----------------------------------------------------------------------

def _load_sample(archive: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Closes and 30-day at-the-money IV of the four underlyings in the vendor sample."""
    from pm_agent.research.chains import _DIR, _SUFFIX, days

    cols = ["underlying", "expiration", "strike", "type", "iv", "underlying_close"]
    close, iv = {}, {}
    with zipfile.ZipFile(archive) as z:
        for d in days(archive):
            df = pd.read_csv(io.BytesIO(z.read(f"{_DIR}{d}{_SUFFIX}")), usecols=cols,
                             low_memory=False)
            by = {s: g for s, g in df.groupby("underlying") if s in _SAMPLE}
            close[d] = {s: float(g["underlying_close"].iloc[0]) for s, g in by.items()}
            iv[d] = {s: atm_iv(g, d) for s, g in by.items()}
    c, v = (pd.DataFrame.from_dict(x, orient="index").astype(float) for x in (close, iv))
    c.index, v.index = pd.to_datetime(c.index), pd.to_datetime(v.index)
    return pd.DataFrame({s: split_adjust(c[s], _SAMPLE[s]) for s in c}), v


def _prices(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, index_col=0, parse_dates=True).sort_index()


def _models(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    out = {}
    for item in args.models:
        name, _, path = item.partition("=")
        out[name] = read_forecasts(Path(path))
        require_after_cutoff(out[name], args.cutoff)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="forecast_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("sample")
    p.add_argument("archive", type=Path)
    p.add_argument("--horizon", type=int, default=20)
    for name in ("vol", "rank"):
        p = sub.add_parser(name)
        p.add_argument("prices", type=Path)
        p.add_argument("models", nargs="+", metavar="NAME=CSV")
        p.add_argument("--cutoff", type=date.fromisoformat, required=True)
        p.add_argument("--horizon", type=int, default=20)
        if name == "rank":
            p.add_argument("--top", type=int, default=5)
            p.add_argument("--cost-bps", type=float, default=10.0)
    args = ap.parse_args(argv)
    h = args.horizon
    pd.set_option("display.width", 120)

    if args.cmd == "sample":
        closes, iv = _load_sample(args.archive)
        fc = {k: f(closes, h) for k, f in BASELINES.items()} | {"atm_iv": iv}
        print(score_vol(closes, fc, h, "trailing").round(4))
        for s in closes:
            one = {k: v[[s]] for k, v in fc.items()}
            print(f"\n{s}\n{score_vol(closes[[s]], one, h, 'trailing').round(4)}")
        return 0
    prices, models = _prices(args.prices), _models(args)
    if args.cmd == "vol":
        fc = {k: f(prices, h) for k, f in BASELINES.items()} | models
        print(score_vol(prices, fc, h, "har").round(4))
        return 0
    fwd = forward_open_return(prices, h)
    models = common(models | {"momentum_126d": prices / prices.shift(126) - 1})
    for name, m in models.items():
        ic, t = rank_ic(m, fwd), top_k(m, fwd, args.top, h, args.cost_bps)
        lo, hi = _block_ci(ic.to_numpy(), block_rows(ic.index, prices.index, h))
        print(f"{name}: IC {ic.mean():.4f} [{lo:.4f}, {hi:.4f}] on {len(ic)} dates; top "
              f"{args.top} net {t['net'].mean():.4%}, excess {t['excess'].mean():.4%} per "
              f"{h} sessions, {len(t)} periods")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
