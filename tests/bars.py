"""Synthetic daily-bar frames for data/screen tests."""

import numpy as np
import pandas as pd


def make_bars(closes, spread: float = 0.01) -> pd.DataFrame:
    """OHLCV frame from closes; high/low = close * (1 ± spread). Business-day index."""
    c = np.asarray(closes, dtype=float)
    idx = pd.bdate_range(end="2026-12-07", periods=len(c))
    return pd.DataFrame(
        {"open": c, "high": c * (1 + spread), "low": c * (1 - spread), "close": c,
         "volume": 1_000_000.0},
        index=idx,
    )


def trend(n: int, daily: float, start: float = 100.0) -> list[float]:
    """Geometric trend with +/- tiny deterministic wiggle (keeps RSI < 100)."""
    out, p = [], start
    for i in range(n):
        p *= 1 + daily + (0.0005 if i % 2 else -0.0005)
        out.append(p)
    return out
