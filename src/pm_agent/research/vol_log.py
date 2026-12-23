"""Once a day, after the journal: record volatility forecasts next to implied volatility.

Log only. Nothing in the agent reads these records: they exist so the regression chosen in
``docs/research/2026-12-23-open-trading-models.md`` can be scored later on data that did
not exist when it was chosen, and against implied volatility on single stocks.

One ``vol_forecast`` event per day: ``date`` (last bar), ``horizon`` in sessions and, per
symbol, ``close``, ``trailing``, ``log_har``, ``log_har_year`` and ``implied`` (null when
unknown), the volatilities annualised in percent.
"""

import asyncio
import logging
import math

import pandas as pd

from pm_agent.broker.base import Broker
from pm_agent.data.universe import fetch_bars
from pm_agent.research.forecast_eval import har, trailing
from pm_agent.store import Store

log = logging.getLogger(__name__)

HORIZON = 20
DAYS = 740  # about three years: a 250-day term needs a year before its first fitted row
TIMEOUT_S = 300.0  # the job loop waits for this, so it must end
_CONCURRENCY = 5


async def _implied(broker: Broker, symbols: list[str]) -> dict[str, float | None]:
    sem = asyncio.Semaphore(_CONCURRENCY)

    async def one(sym: str) -> float | None:
        async with sem:
            try:
                return await broker.implied_vol(sym)
            except Exception as e:  # noqa: BLE001 - one bad symbol must not sink the day
                log.warning("volatility log: implied volatility failed for %s: %r", sym, e)
                return None

    return dict(zip(symbols, await asyncio.gather(*(one(s) for s in symbols)), strict=True))


def _num(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else round(float(x), 4)


async def _record(broker: Broker, store: Store, symbols: list[str]) -> None:
    bars = await fetch_bars(broker, symbols, DAYS)
    closes = pd.DataFrame({s: df["close"] for s, df in bars.items()}).sort_index()
    if closes.empty:
        raise ValueError("no bars")
    last = closes.iloc[-1].dropna()
    implied = await _implied(broker, list(last.index))
    vols = {
        "trailing": trailing(closes, HORIZON),
        "log_har": har(closes, HORIZON, corrected=True, last_only=True),
        "log_har_year": har(closes, HORIZON, corrected=True, lags=(5, 22, 250),
                            last_only=True),
    }
    rows = {s: {"close": _num(last[s])}
            | {k: _num(v[s].iloc[-1] * 100) for k, v in vols.items()}
            | {"implied": _num(implied[s])} for s in last.index}
    store.log_event("vol_forecast", {"date": closes.index[-1].date(), "horizon": HORIZON,
                                     "symbols": rows})
    log.info("volatility log: %d symbols, %d with implied volatility", len(rows),
             sum(r["implied"] is not None for r in rows.values()))


async def record(broker: Broker, store: Store, symbols: list[str]) -> None:
    """Record today's forecasts. Never raises: a failure is logged and the day is lost."""
    try:
        async with asyncio.timeout(TIMEOUT_S):
            await _record(broker, store, symbols)
    except Exception:
        log.exception("volatility log failed; nothing recorded today")
