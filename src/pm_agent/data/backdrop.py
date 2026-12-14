"""Market backdrop for the daily cycle (spec §5.1). Never raises: each optional input is
None (including the S&P 500 and breadth fields) when its source fails, with a logged warning.

Sources (all via the broker's daily bars; last close):
* VIX: index ``VIX``.
* us10y: index ``TNX``. IB may quote it as yield x 10 (e.g. 42.5); a value above 20 is
  divided by 10 (a real yield is never that high).
* us2y: always None in v1: IB has no 2-year yield index we can rely on (``IRX`` is the
  13-week bill). Fill in when a source is picked.
* dxy: index ``DXY``; None if the account has no such data.
* S&P 500: index ``SPX``, falling back to ``SPY`` bars (readable though not purchasable).
"""

import logging
from collections.abc import Awaitable, Callable
from datetime import date

import pandas as pd
from pydantic import BaseModel

from pm_agent.broker.base import Broker
from pm_agent.data.calendars import earnings_dates, econ_events
from pm_agent.data.universe import fetch_bars

log = logging.getLogger(__name__)

SPX_DAYS = 250
BREADTH_DAYS = 60


class Backdrop(BaseModel):
    vix: float | None
    us2y: float | None
    us10y: float | None
    dxy: float | None
    spx_close: float | None
    spx_ma50: float | None
    spx_ma200: float | None
    breadth_above_ma50_pct: float | None
    econ_events: list[str]
    earnings: dict[str, date]
    # Last session the earnings calendar answered for; None = unknown or calendar down.
    earnings_through: date | None = None


def _last_close(df: pd.DataFrame | None) -> float | None:
    if df is None or df.empty:
        return None
    s = df["close"].dropna()
    if s.empty:
        return None
    v = float(s.iloc[-1])
    return v if v > 0 else None


async def _index_last(broker: Broker, symbol: str) -> float | None:
    try:
        v = _last_close(await broker.bars(symbol, 5, kind="IND"))
    except Exception as e:  # noqa: BLE001
        log.warning("backdrop: %s unavailable: %r", symbol, e)
        return None
    if v is None:
        log.warning("backdrop: %s returned no data", symbol)
    return v


async def spx_bars(broker: Broker) -> pd.DataFrame | None:
    """S&P 500 daily bars (SPX, else SPY as a proxy), or None."""
    for sym, kind in (("SPX", "IND"), ("SPY", "STK")):
        try:
            df = await broker.bars(sym, SPX_DAYS, kind=kind)  # type: ignore[arg-type]
            if df is not None and not df.empty:
                return df
            log.warning("backdrop: %s returned no data", sym)
        except Exception as e:  # noqa: BLE001
            log.warning("backdrop: %s bars failed: %r", sym, e)
    return None


def _breadth(bars: dict[str, pd.DataFrame]) -> float | None:
    ok = [df["close"] for df in bars.values() if len(df) >= 50]
    if not ok:
        return None
    above = sum(1 for c in ok if c.iloc[-1] > c.tail(50).mean())
    return 100.0 * above / len(ok)


async def build_backdrop(
    broker: Broker, universe: list[str], today: date, *,
    bars: dict[str, pd.DataFrame] | None = None,
    econ_fn: Callable[[date], Awaitable[list[str]]] = econ_events,
    earnings_fn: Callable[[list[str], date], Awaitable[dict[str, date]]] = earnings_dates,
    spx: pd.DataFrame | None = None,
) -> Backdrop:
    """``bars``: already-fetched universe bars (>= 50 each) to avoid a second fetch.
    ``spx``: already-fetched S&P 500 bars (fetched here if None)."""
    vix = await _index_last(broker, "VIX")
    tnx = await _index_last(broker, "TNX")
    us10y = None if tnx is None else (tnx / 10 if tnx > 20 else tnx)
    dxy = await _index_last(broker, "DXY")

    if spx is None:
        spx = await spx_bars(broker)
    if spx is None:
        spx_close = spx_ma50 = spx_ma200 = None
    else:
        c = spx["close"].astype(float)
        spx_close = float(c.iloc[-1])
        spx_ma50 = float(c.tail(50).mean()) if len(c) >= 50 else None
        spx_ma200 = float(c.tail(200).mean()) if len(c) >= 200 else None

    try:
        ub = bars if bars is not None else await fetch_bars(broker, universe, BREADTH_DAYS)
        breadth = _breadth(ub)
    except Exception as e:  # noqa: BLE001
        log.warning("backdrop: breadth failed: %r", e)
        breadth = None

    try:
        events = await econ_fn(today)
    except Exception as e:  # noqa: BLE001
        log.warning("backdrop: econ events failed: %r", e)
        events = []
    try:
        earn = await earnings_fn(universe, today)
    except Exception as e:  # noqa: BLE001
        log.warning("backdrop: earnings dates failed: %r", e)
        earn = {}

    return Backdrop(vix=vix, us2y=None, us10y=us10y, dxy=dxy, spx_close=spx_close,
                    spx_ma50=spx_ma50, spx_ma200=spx_ma200, breadth_above_ma50_pct=breadth,
                    econ_events=events, earnings=earn,
                    earnings_through=getattr(earn, "through", None))
