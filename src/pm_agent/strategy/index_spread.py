"""The XSP call debit spread rule (spec 2026-12-16 §5): which contract to trade.

Pure functions with no I/O, so the backtest and the agent apply the same rule. Prices and
strikes are in XSP points; for SPX divide both by 10 first.
"""

import math
from collections.abc import Iterable
from datetime import date

TARGET_DAYS = 91
MIN_DAYS = 75
MAX_DAYS = 110
WIDTH = 3.0
MAX_WIDTH = 5.0
MAX_CENTRE_GAP = 2.5  # half of the widest spread: further off it is not centred on spot


def target_expiry(expiries: Iterable[date], today: date) -> date | None:
    """Listed expiry closest to 91 days out, between 75 and 110; a tie takes the earlier."""
    ok = [e for e in expiries if MIN_DAYS <= (e - today).days <= MAX_DAYS]
    return min(ok, key=lambda e: (abs((e - today).days - TARGET_DAYS), e), default=None)


def target_strikes(strikes: Iterable[float], spot: float) -> tuple[float, float] | None:
    """``(long, short)`` call strikes: the narrowest listed width from $3 to $5 with a pair
    centred within ``MAX_CENTRE_GAP`` of ``spot``; the pair centred nearest it. None if
    there is none."""
    if not (math.isfinite(spot) and spot > 0):
        return None
    near = sorted({k for k in strikes if abs(k - spot) <= MAX_CENTRE_GAP + MAX_WIDTH})
    best: tuple[float, float, float, float] | None = None
    for i, lo in enumerate(near):
        for hi in near[i + 1:]:
            width = round(hi - lo, 4)
            gap = round(abs((lo + hi) / 2 - spot), 4)
            if WIDTH <= width <= MAX_WIDTH and gap <= MAX_CENTRE_GAP:
                cand = (width, gap, lo, hi)
                best = cand if best is None else min(best, cand)
    return None if best is None else (best[2], best[3])
