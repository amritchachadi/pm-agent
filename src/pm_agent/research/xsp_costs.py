"""What the rule's XSP spread costs to trade (spec 2026-12-16 §6, Phase 0).

``python -m pm_agent.research.xsp_costs once``    measure now and print it (nothing saved)
``python -m pm_agent.research.xsp_costs record``  measure at 10:15, 12:30 and 15:00 ET until
                                                  10 sessions have a usable quote
``python -m pm_agent.research.xsp_costs report``  the verdict so far

Read-only: its own IB client ID, a read-only API session, no orders. Delayed quotes are
fine, since only the width of the market matters. Rows go to ``data/research/`` (one JSON
object per line), so a restart continues the count and repeats no slot.
"""

import asyncio
import json
import logging
import math
import statistics
import sys
from contextlib import suppress
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

from ib_async import IB, Index, Option

from pm_agent.scheduler import NY, _session_bounds
from pm_agent.strategy.index_spread import target_expiry, target_strikes

log = logging.getLogger(__name__)

TIMES = (time(10, 15), time(12, 30), time(15, 0))
WINDOW = timedelta(minutes=20)  # how long a slot may be retried before it is a miss
RETRY_S = 60.0
SESSIONS = 10
MAX_ATTEMPTED = 15  # give up after this many sessions, usable or not
GATE = 0.06  # USD per share per leg
MIN_USABLE = 2 / 3
CLIENT_ID = 33
DELAYED = 3  # not frozen: outside market hours there is no quote, rather than an old one
TIMEOUT_S = 30.0
QUOTE_TRIES = 5
QUOTE_WAIT_S = 3.0
OUT = Path(__file__).resolve().parents[3] / "data" / "research" / "xsp_costs.jsonl"


# -- when ------------------------------------------------------------------------------

def slots(day: date) -> list[datetime]:
    """Measuring times on ``day``: none when NYSE is closed or at or after its close."""
    bounds = _session_bounds(day)
    if bounds is None:
        return []
    return [s for t in TIMES if (s := datetime.combine(day, t, tzinfo=NY)) < bounds[1]]


def next_slot(now: datetime, done: set[str]) -> datetime:
    """The first slot not yet recorded whose window is still open or ahead."""
    day = now.astimezone(NY).date()
    while True:
        for s in slots(day):
            if s.isoformat() not in done and now < s + WINDOW:
                return s
        day += timedelta(days=1)


# -- what ------------------------------------------------------------------------------

def _price(x: Any) -> float | None:
    return float(x) if x is not None and math.isfinite(x) and x > 0 else None


def leg_costs(long: Any, short: Any) -> dict:
    """Debit at the mids and expected slippage per leg (half the quoted width, averaged).
    A one-sided or crossed leg makes the quote unusable; it never counts as free."""
    lb, la, sb, sa = (_price(x) for x in (long.bid, long.ask, short.bid, short.ask))
    out = {"long_bid": lb, "long_ask": la, "short_bid": sb, "short_ask": sa,
           "usable": False, "slippage": None, "debit": None}
    if None in (lb, la, sb, sa) or lb > la or sb > sa:  # type: ignore[operator]
        return out
    return out | {"usable": True,
                  "slippage": round(((la - lb) + (sa - sb)) / 4, 4),  # type: ignore[operator]
                  "debit": round((lb + la - sb - sa) / 2, 4)}  # type: ignore[operator]


async def measure(ib: Any, now: datetime) -> dict:
    """The rule's contract and its quotes now. LookupError if IB lists no such contract."""
    today = now.astimezone(NY).date()
    (index,) = await ib.qualifyContractsAsync(Index("XSP", "CBOE", "USD"))
    (t,) = await asyncio.wait_for(ib.reqTickersAsync(index), TIMEOUT_S)
    spot = _price(t.last) or _price(t.close)
    if spot is None:
        raise LookupError("no XSP index level")
    chains = await asyncio.wait_for(
        ib.reqSecDefOptParamsAsync("XSP", "", "IND", index.conId), TIMEOUT_S)
    listed = {datetime.strptime(e, "%Y%m%d").date()
              for c in chains if c.exchange == "SMART" for e in c.expirations}
    expiry = target_expiry(listed, today)
    if expiry is None:
        raise LookupError("no XSP expiry 75 to 110 days out")
    details = await asyncio.wait_for(ib.reqContractDetailsAsync(
        Option("XSP", expiry.strftime("%Y%m%d"), right="C", exchange="SMART",
               currency="USD")), TIMEOUT_S)
    by_strike = {d.contract.strike: d for d in details}
    pair = target_strikes(by_strike, spot)
    if pair is None:
        raise LookupError(f"no $3 to $5 pair of strikes near {spot:g} for {expiry}")
    legs = [by_strike[k].contract for k in pair]
    ticks = [ib.reqMktData(c, "101", False, False) for c in legs]
    try:
        costs: dict = {}
        for _ in range(QUOTE_TRIES):
            await asyncio.sleep(QUOTE_WAIT_S)
            costs = leg_costs(*ticks)
            if costs["usable"]:
                break
        oi = [_oi(x) for x in ticks]
    finally:
        for c in legs:
            ib.cancelMktData(c)
    d = by_strike[pair[0]]
    return {"measured_at": now.isoformat(), "spot": spot, "expiry": expiry.isoformat(),
            "days": (expiry - today).days, "long": pair[0], "short": pair[1],
            "trading_class": d.contract.tradingClass, "min_tick": float(d.minTick),
            "last_trade": f"{d.realExpirationDate} {d.lastTradeTime}".strip(),
            "open_interest": None if None in oi else min(oi), **costs}  # type: ignore[type-var]


def _oi(t: Any) -> int | None:
    v = t.callOpenInterest
    return int(v) if v is not None and math.isfinite(v) and v >= 0 else None


# -- storage and verdict ---------------------------------------------------------------

def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def _days(rows: list[dict]) -> set[str]:
    return {r["slot"][:10] for r in rows}


def sessions(rows: list[dict]) -> int:
    """Sessions with at least one usable quote."""
    return len(_days([r for r in rows if r["usable"]]))


def report(rows: list[dict]) -> str:
    good = sorted(r["slippage"] for r in rows if r["usable"])
    lines = [f"XSP spread costs: {len(good)} of {len(rows)} usable, {sessions(rows)} of "
             f"{SESSIONS} sessions"]
    if good:
        med = statistics.median(good)
        p90 = good[math.ceil(0.9 * len(good)) - 1]
        debit = statistics.median(r["debit"] for r in rows if r["usable"])
        lines.append(f"slippage per leg: median ${med:.3f}, 90th percentile ${p90:.3f} "
                     f"(gate ${GATE:.2f}); median debit ${debit:.2f}")
        ois = [r["open_interest"] for r in rows if r.get("open_interest") is not None]
        if ois:
            lines.append(f"open interest, smaller leg: median {statistics.median(ois):g}")
    if sessions(rows) < SESSIONS or len(good) < MIN_USABLE * len(rows):
        lines.append("verdict: NOT ENOUGH DATA")
    else:
        lines.append(f"verdict: {'PASS' if med <= GATE else 'FAIL'}")
    return "\n".join(lines)


# -- running ---------------------------------------------------------------------------

async def _measure_once() -> dict:
    ib = IB()
    try:
        await ib.connectAsync("127.0.0.1", 4002, clientId=CLIENT_ID, readonly=True)
        ib.reqMarketDataType(DELAYED)
        return await measure(ib, datetime.now(NY))
    finally:
        with suppress(Exception):
            ib.disconnect()


async def _fill_slot(slot: datetime) -> dict:
    """Retry until the slot has a usable quote or its window closes: then it is a miss."""
    row: dict = {"usable": False, "slippage": None, "debit": None, "open_interest": None}
    while True:
        try:
            row = await _measure_once()
        except Exception as e:  # noqa: BLE001 - Gateway down or no data: try again
            row["error"] = f"{type(e).__name__}: {e}"
            log.warning("%s: %s", slot.isoformat(), row["error"])
        if row["usable"] or datetime.now(NY) + timedelta(seconds=RETRY_S) >= slot + WINDOW:
            return {"slot": slot.isoformat(), **row}
        await asyncio.sleep(RETRY_S)


async def record(path: Path) -> None:
    while True:
        rows = load(path)
        if sessions(rows) >= SESSIONS or len(_days(rows)) >= MAX_ATTEMPTED:
            break
        slot = next_slot(datetime.now(NY), {r["slot"] for r in rows})
        log.info("next measurement at %s", slot.isoformat())
        # Short sleeps: a long one drifts when the Mac sleeps.
        while (wait := (slot - datetime.now(NY)).total_seconds()) > 0:
            await asyncio.sleep(min(wait, 60.0))
        row = await _fill_slot(slot)
        append(path, row)
        log.info("recorded %s", json.dumps(row))
    log.info("finished\n%s", report(load(path)))


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("ib_async").setLevel(logging.ERROR)
    cmd = argv[0] if len(argv) == 1 else ""
    if cmd == "once":
        print(json.dumps(asyncio.run(_measure_once()), indent=2))
    elif cmd == "record":
        asyncio.run(record(OUT))
    elif cmd == "report":
        print(report(load(OUT)))
    else:
        print("usage: python -m pm_agent.research.xsp_costs once|record|report")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
