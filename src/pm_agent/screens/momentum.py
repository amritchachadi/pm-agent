"""Momentum and pullback screens over daily bars (spec §5.2)."""

import logging
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

MIN_BARS = 210
RET_DAYS = 126
TOP_FRACTION = 0.20
MAX_HITS = 10


class ScreenHit(NamedTuple):
    symbol: str
    signal: Literal["momentum", "pullback"]
    score: float
    close: float
    atr20: float


def rsi_wilder(close: pd.Series, n: int = 14) -> float:
    """Wilder RSI of the last bar (smoothing alpha = 1/n, seeded from the first change)."""
    d = close.diff().dropna()
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean().iloc[-1]
    if loss == 0:
        return 100.0 if gain > 0 else 50.0
    return float(100 - 100 / (1 + gain / loss))


def atr_simple(df: pd.DataFrame, n: int = 20) -> float:
    """Simple mean of the last ``n`` true ranges."""
    prev = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(),
                    (df["low"] - prev).abs()], axis=1).max(axis=1)
    return float(tr.tail(n).mean())


def screen(bars: dict[str, pd.DataFrame]) -> list[ScreenHit]:
    """Top 10 hits by score. Symbols with fewer than 210 bars are skipped.

    * momentum: close > MA50 > MA200 and 126-day return in the top 20% of the (eligible)
      universe; score = that return.
    * pullback: close > MA200, |close - MA20| <= ATR(20), RSI(14) < 45; score = distance
      below MA20 in ATRs.
    A symbol hits at most once; momentum wins if both apply. Scores are on different
    scales (return vs ATRs) and are ranked together as specified.
    """
    rows: dict[str, dict] = {}
    for sym, df in bars.items():
        if df is None or len(df) < MIN_BARS:
            continue
        c = df["close"].astype(float)
        if c.isna().tail(MIN_BARS).any():
            log.warning("screen: NaN closes in %s, skipped", sym)
            continue
        atr = atr_simple(df)
        if not np.isfinite(atr) or atr <= 0:
            continue
        rows[sym] = {
            "close": float(c.iloc[-1]), "atr": atr,
            "ma20": float(c.tail(20).mean()), "ma50": float(c.tail(50).mean()),
            "ma200": float(c.tail(200).mean()),
            "ret": float(c.iloc[-1] / c.iloc[-1 - RET_DAYS] - 1),
            "rsi": rsi_wilder(c),
        }
    if not rows:
        return []
    cutoff = float(np.quantile([r["ret"] for r in rows.values()], 1 - TOP_FRACTION))
    hits: list[ScreenHit] = []
    for sym, r in rows.items():
        if r["close"] > r["ma50"] > r["ma200"] and r["ret"] >= cutoff:
            hits.append(ScreenHit(sym, "momentum", r["ret"], r["close"], r["atr"]))
        elif (r["close"] > r["ma200"] and abs(r["close"] - r["ma20"]) <= r["atr"]
              and r["rsi"] < 45):
            hits.append(ScreenHit(sym, "pullback", (r["ma20"] - r["close"]) / r["atr"],
                                  r["close"], r["atr"]))
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:MAX_HITS]
