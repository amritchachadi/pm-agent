"""Trading-day timetable (spec §5): NYSE (exchange_calendars ``XNYS``) sessions only,
times in America/New_York.

On an early-close day (close before 16:00) ``eod_cancel`` moves to 10 minutes before the
close and reviews at or after the close are dropped.
"""

from datetime import date, datetime, time, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import exchange_calendars as xcals

from pm_agent.config import Schedule

NY = ZoneInfo("America/New_York")
REGULAR_CLOSE = time(16, 0)
EARLY_CLOSE_EOD_LEAD = timedelta(minutes=10)

JOB_NAMES = ("morning", "proposals", "review", "eod_cancel", "journal")


@lru_cache(maxsize=4)
def _xnys(year: int) -> xcals.ExchangeCalendar:
    """XNYS covering ``year`` ± 1. Keyed by year, so a process running for years never
    asks a calendar built at startup about a date past its end (DateOutOfBounds)."""
    return xcals.get_calendar("XNYS", start=f"{year - 1}-01-01", end=f"{year + 1}-12-31")


def _session_bounds(day: date) -> tuple[datetime, datetime] | None:
    cal = _xnys(day.year)
    if not cal.is_session(day.isoformat()):
        return None
    open_ = cal.session_open(day.isoformat()).to_pydatetime().astimezone(NY)
    close = cal.session_close(day.isoformat()).to_pydatetime().astimezone(NY)
    return open_, close


def todays_jobs(day: date, schedule: Schedule) -> list[tuple[datetime, str]]:
    """``(when, job name)`` for ``day``, in time order; empty if NYSE is closed."""
    bounds = _session_bounds(day)
    if bounds is None:
        return []
    _, close = bounds

    def at(t: time) -> datetime:
        return datetime.combine(day, t, tzinfo=NY)

    early = close.timetz().replace(tzinfo=None) < REGULAR_CLOSE
    jobs = [(at(schedule.morning), "morning"), (at(schedule.proposals), "proposals")]
    jobs += [(at(t), "review") for t in schedule.reviews if not early or at(t) < close]
    eod = close - EARLY_CLOSE_EOD_LEAD if early else at(schedule.eod_cancel)
    jobs += [(eod, "eod_cancel"), (at(schedule.journal), "journal")]
    return sorted(jobs, key=lambda j: j[0])


def market_open(now: datetime) -> bool:
    """True during the NYSE session (regular hours, early closes honoured)."""
    local = now.astimezone(NY)
    bounds = _session_bounds(local.date())
    return bounds is not None and bounds[0] <= local < bounds[1]
