"""Trading-day timetable (Task 12). XNYS sessions only; times are America/New_York."""

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from pm_agent.config import Schedule
from pm_agent.scheduler import market_open, todays_jobs

NY = ZoneInfo("America/New_York")


def test_no_jobs_on_weekend_or_holiday():
    assert todays_jobs(date(2026, 12, 25), Schedule()) == []  # Christmas
    assert todays_jobs(date(2026, 12, 12), Schedule()) == []  # Saturday
    assert todays_jobs(date(2026, 12, 13), Schedule()) == []  # Sunday


def test_regular_day_has_the_full_timetable_in_order():
    jobs = todays_jobs(date(2026, 12, 8), Schedule())
    assert [(t.astimezone(NY).time(), n) for t, n in jobs] == [
        (time(8, 30), "morning"),
        (time(9, 45), "proposals"),
        (time(12, 30), "review"),
        (time(15, 0), "review"),
        (time(15, 55), "eod_cancel"),
        (time(16, 30), "journal"),
    ]
    assert all(t.tzinfo is not None for t, _ in jobs)
    assert jobs[0][0] == datetime(2026, 12, 8, 8, 30, tzinfo=NY)


def test_early_close_shifts_eod_cancel():
    jobs = todays_jobs(date(2026, 11, 27), Schedule())  # day after Thanksgiving, 13:00 close
    by_name = [(t.astimezone(NY).time(), n) for t, n in jobs]
    assert (time(12, 50), "eod_cancel") in by_name
    assert (time(15, 55), "eod_cancel") not in by_name
    # 12:30 review is before the close and stays; the 15:00 one is after it and is dropped.
    assert [t for t, n in by_name if n == "review"] == [time(12, 30)]
    assert [n for _, n in by_name] == ["morning", "proposals", "review", "eod_cancel",
                                       "journal"]


def test_market_open():
    assert market_open(datetime(2026, 12, 8, 10, 0, tzinfo=NY))
    assert not market_open(datetime(2026, 12, 8, 9, 0, tzinfo=NY))
    assert not market_open(datetime(2026, 12, 8, 16, 1, tzinfo=NY))
    assert not market_open(datetime(2026, 11, 27, 13, 30, tzinfo=NY))  # early close
    assert not market_open(datetime(2026, 12, 25, 11, 0, tzinfo=NY))
