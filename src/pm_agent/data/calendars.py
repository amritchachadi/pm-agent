"""Earnings and macro calendars. Both fail soft: any error is logged and yields empty data.

* ``earnings_dates``: Nasdaq's public earnings calendar JSON, one request per NYSE session
  over the next 10 sessions (today included). Unofficial endpoint: shape or availability
  may change without notice, in which case the result is simply empty.
* ``econ_events``: the hand-maintained ``config/econ_calendar.yaml`` (owner maintains it).
"""

import logging
from collections.abc import Awaitable, Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import httpx
import yaml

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

EarningsFetch = Callable[[date], Awaitable[dict]]


async def _nasdaq_fetch(d: date) -> dict:
    async with httpx.AsyncClient(timeout=5.0, headers=_HEADERS) as c:
        r = await c.get(NASDAQ_URL, params={"date": d.isoformat()})
        r.raise_for_status()
        return r.json()


def _sessions(start: date, n: int) -> list[date]:
    """``n`` + 1 NYSE sessions: ``start`` (if a session) and the next ``n`` after it."""
    cal = xcals.get_calendar("XNYS")
    out: list[date] = []
    d = start
    while len(out) < n + 1:
        if cal.is_session(d.isoformat()):
            out.append(d)
        d += timedelta(days=1)
    return out


async def earnings_dates(symbols: list[str], today: date | None = None,
                         fetch: EarningsFetch | None = None) -> dict[str, date]:
    """Earliest upcoming earnings date per symbol within the next 10 sessions."""
    fetch = fetch or _nasdaq_fetch
    today = today or datetime.now(ZoneInfo("America/New_York")).date()
    wanted = {s.upper() for s in symbols}
    out: dict[str, date] = {}
    try:
        days = _sessions(today, EARNINGS_SESSIONS)
    except Exception as e:  # noqa: BLE001
        log.warning("earnings calendar: session lookup failed: %r", e)
        return {}
    for d in days:
        try:
            payload = await fetch(d)
            rows = ((payload or {}).get("data") or {}).get("rows") or []
            for row in rows:
                sym = str(row.get("symbol", "")).upper()
                if sym in wanted and sym not in out:
                    out[sym] = d
        except Exception as e:  # noqa: BLE001
            log.warning("earnings calendar failed for %s: %r", d, e)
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
