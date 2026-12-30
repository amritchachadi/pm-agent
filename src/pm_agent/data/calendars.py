"""Earnings and macro calendars. Both fail soft: any error is logged and yields empty data.

* ``earnings_dates``: Nasdaq's public earnings calendar JSON, one request per NYSE session
  over the next 10 sessions (today included). Unofficial endpoint: shape or availability
  may change without notice, in which case the result is simply empty.
* ``econ_events``: the hand-maintained ``config/econ_calendar.yaml`` (owner maintains it).
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import yaml

from pm_agent.scheduler import xnys

log = logging.getLogger(__name__)

NASDAQ_URL = "https://api.nasdaq.com/api/calendar/earnings"
_HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
    "Accept": "application/json",
}
DEFAULT_CFG = Path(__file__).resolve().parents[3] / "config"
ECON_LOOKAHEAD_DAYS = 2
EARNINGS_SESSIONS = 10
# Nasdaq answers in 8-10 s (measured 2026-12-14); a 5 s timeout lost every date.
NASDAQ_TIMEOUT_S = 30.0
EARNINGS_CONCURRENCY = 6

EarningsFetch = Callable[[date], Awaitable[dict]]


class EarningsDates(dict):
    """``{symbol: earliest earnings date}`` that also says how far the calendar was read.

    ``through`` is the last session whose request answered, or None when none did. A
    symbol missing from the dict means "nothing before ``through``", not "unknown".
    """

    def __init__(self, *args, through: date | None = None) -> None:
        super().__init__(*args)
        self.through = through


async def _nasdaq_fetch(d: date) -> dict:
    async with httpx.AsyncClient(timeout=NASDAQ_TIMEOUT_S, headers=_HEADERS) as c:
        r = await c.get(NASDAQ_URL, params={"date": d.isoformat()})
        r.raise_for_status()
        return r.json()


def _sessions(start: date, n: int) -> list[date]:
    """``n`` + 1 NYSE sessions: ``start`` (if a session) and the next ``n`` after it."""
    out: list[date] = []
    d = start
    while len(out) < n + 1:
        if xnys(d.year).is_session(d.isoformat()):
            out.append(d)
        d += timedelta(days=1)
    return out


async def earnings_dates(symbols: list[str], today: date | None = None,
                         fetch: EarningsFetch | None = None) -> EarningsDates:
    """Earliest upcoming earnings date per symbol within the next 10 sessions."""
    fetch = fetch or _nasdaq_fetch
    today = today or datetime.now(ZoneInfo("America/New_York")).date()
    wanted = {s.upper() for s in symbols}
    out = EarningsDates()
    try:
        days = _sessions(today, EARNINGS_SESSIONS)
    except Exception as e:  # noqa: BLE001
        log.warning("earnings calendar: session lookup failed: %r", e)
        return EarningsDates()
    gate = asyncio.Semaphore(EARNINGS_CONCURRENCY)

    async def one(d: date) -> list | None:
        try:
            async with gate:
                payload = await fetch(d)
            return ((payload or {}).get("data") or {}).get("rows") or []
        except Exception as e:  # noqa: BLE001
            log.warning("earnings calendar failed for %s: %r", d, e)
            return None

    # gather keeps the order of ``days``, so the earliest date still wins.
    through: date | None = None
    for d, rows in zip(days, await asyncio.gather(*(one(d) for d in days))):
        if rows is None:
            continue
        through = d
        for row in rows:
            sym = str(row.get("symbol", "")).upper()
            if sym in wanted and sym not in out:
                out[sym] = d
    out.through = through
    return out


async def econ_events(today: date, cfg_dir: Path = DEFAULT_CFG) -> list[str]:
    """Events dated today through today + 2 days as ``"YYYY-MM-DD event"`` strings."""
    try:
        raw = yaml.safe_load((Path(cfg_dir) / "econ_calendar.yaml").read_text()) or []
        end = today + timedelta(days=ECON_LOOKAHEAD_DAYS)
        found: list[tuple[date, str]] = []
        for item in raw:
            d = item["date"]
            d = d if isinstance(d, date) else date.fromisoformat(str(d))
            if today <= d <= end:
                found.append((d, str(item["event"])))
        return [f"{d.isoformat()} {e}" for d, e in sorted(found)]
    except Exception as e:  # noqa: BLE001
        log.warning("econ calendar unavailable: %r", e)
        return []
