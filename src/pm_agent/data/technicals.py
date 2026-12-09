"""What the thesis memo sees about one idea: a technical snapshot computed from the daily
bars the morning meeting already holds, and the option chain when options are on the table.

Everything here is plain data for the LLM (JSON-friendly: floats, lists, None), computed
in code so Claude reasons from evidence instead of guessing levels.
"""

import math
from collections.abc import Iterable, Mapping
from datetime import date

import numpy as np
import pandas as pd

from pm_agent.screens.momentum import atr_simple, rsi_wilder

# Trading-day windows.
_RET_WINDOWS = {"1m": 21, "3m": 63, "6m": 126}
_YEAR = 252
_YEAR_MIN = 240  # a 250-bar fetch counts as a year


def _f(x: float | None, nd: int = 2) -> float | None:
    """Rounded finite float, else None."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _ret_pct(c: pd.Series, n: int) -> float | None:
    if len(c) <= n:
        return None
    return (c.iloc[-1] / c.iloc[-1 - n] - 1) * 100


def _ret_12m_pct(c: pd.Series) -> float | None:
    if len(c) < _YEAR_MIN:
        return None
    start = c.iloc[max(0, len(c) - 1 - _YEAR)]
    return (c.iloc[-1] / start - 1) * 100


def _ma(c: pd.Series, n: int) -> float | None:
    return float(c.tail(n).mean()) if len(c) >= n else None


def _rv_pct(c: pd.Series, n: int) -> float | None:
    r = np.log(c).diff().dropna()
    if len(r) < n:
        return None
    return float(r.tail(n).std(ddof=1) * math.sqrt(_YEAR) * 100)


def snapshot(df: pd.DataFrame, *, spx: pd.DataFrame | None = None,
             ret_6m_rank_pct: float | None = None) -> dict:
    """Technical snapshot of one symbol from its daily bars (oldest first).

    ``spx``: S&P 500 daily bars for relative strength. ``ret_6m_rank_pct``: where the
    6-month return ranks in the screened universe (100 = best). Empty frame: ``{}``.
    """
    if df is None or df.empty:
        return {}
    c = df["close"].astype(float).dropna()
    if c.empty:
        return {}
    close = float(c.iloc[-1])
    atr = atr_simple(df) if len(df) > 1 else None
    ma = {n: _ma(c, n) for n in (20, 50, 200)}

    def vs_ma(n: int) -> float | None:
        m = ma[n]
        return None if m is None or not atr else (close - m) / atr

    year = df.tail(_YEAR)
    high_52w = float(year["high"].max())
    low_52w = float(year["low"].min())
    vol = df["volume"].astype(float)
    v20, v50 = vol.tail(20).mean(), vol.tail(50).mean()

    rets = {k: _ret_pct(c, n) for k, n in _RET_WINDOWS.items()}
    spx_rets: dict[str, float | None] = {"3m": None, "6m": None}
    if spx is not None and not spx.empty:
        sc = spx["close"].astype(float).dropna()
        spx_rets = {k: _ret_pct(sc, _RET_WINDOWS[k]) for k in spx_rets}

    def rel(k: str) -> float | None:
        a, b = rets[k], spx_rets[k]
        return None if a is None or b is None else a - b

    weekly = c.copy()
    weekly.index = pd.DatetimeIndex(weekly.index)
    weekly = weekly.resample("W-FRI").last().dropna().tail(52)

    out = {
        "close": _f(close),
        "atr20": _f(atr),
        "ma20": _f(ma[20]), "ma50": _f(ma[50]), "ma200": _f(ma[200]),
        "close_vs_ma20_atr": _f(vs_ma(20)),
        "close_vs_ma50_atr": _f(vs_ma(50)),
        "close_vs_ma200_atr": _f(vs_ma(200)),
        "ret_1m_pct": _f(rets["1m"]), "ret_3m_pct": _f(rets["3m"]),
        "ret_6m_pct": _f(rets["6m"]), "ret_12m_pct": _f(_ret_12m_pct(c)),
        "ret_6m_universe_rank_pct": _f(ret_6m_rank_pct, 1),
        "spx_ret_3m_pct": _f(spx_rets["3m"]), "spx_ret_6m_pct": _f(spx_rets["6m"]),
        "rel_strength_3m_pct": _f(rel("3m")), "rel_strength_6m_pct": _f(rel("6m")),
        "rsi14": _f(rsi_wilder(c), 1) if len(c) > 14 else None,
        "high_52w": _f(high_52w), "low_52w": _f(low_52w),
        "pct_off_high": _f((close / high_52w - 1) * 100) if high_52w > 0 else None,
        "low_10d": _f(df["low"].tail(10).min()),
        "low_20d": _f(df["low"].tail(20).min()),
        "volume_20d_vs_50d": _f(v20 / v50 if v50 else None),
        "realized_vol_20d_pct": _f(_rv_pct(c, 20), 1),
        "realized_vol_60d_pct": _f(_rv_pct(c, 60), 1),
        "closes_60d": [float(round(x, 2)) for x in c.tail(60)],
        "weekly_closes_1y": [float(round(x, 2)) for x in weekly],
    }
    return out


def monthly_expiries(expiries: Iterable[date], *, today: date, min_days: int = 10,
                     max_days: int = 200, limit: int = 4) -> list[date]:
    """The standard monthly expiries (third Friday, or the Thursday before when that
    Friday is a holiday) ``min_days`` to ``max_days`` out, nearest first, at most
    ``limit``. Monthlies carry the full strike ladder; weeklies often do not."""
    all_ = set(expiries)

    def monthly(e: date) -> bool:
        if e.weekday() == 4:
            return 15 <= e.day <= 21
        return (e.weekday() == 3 and 14 <= e.day <= 20
                and date.fromordinal(e.toordinal() + 1) not in all_)

    picks = sorted(e for e in all_ if monthly(e) and min_days <= (e - today).days <= max_days)
    return picks[:limit]


def option_context(strikes_by_expiry: Mapping[date, Iterable[float]], *, close: float,
                   implied_vol_pct: float | None, strike_band_pct: float = 25.0) -> dict:
    """For each expiry, the strikes listed for it within ``strike_band_pct`` of
    ``close``, plus the underlying's implied volatility (None: unknown)."""
    lo, hi = close * (1 - strike_band_pct / 100), close * (1 + strike_band_pct / 100)
    exps = [{"expiry": e.isoformat(),
             "strikes_near_price": sorted({float(k) for k in ks if lo <= k <= hi})}
            for e, ks in sorted(strikes_by_expiry.items())]
    iv = _f(implied_vol_pct, 1)
    note = ("Choose option legs only from these expiries and, for each, only its listed "
            "strikes.")
    if iv is None:
        note += (" Implied volatility is unknown: you cannot tell rich from cheap, so "
                 "prefer stock unless the case for an option holds without it.")
    return {"expiries": exps, "implied_vol_pct": iv, "note": note}
