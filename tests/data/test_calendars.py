from datetime import date
from pathlib import Path

import yaml

from pm_agent.data.calendars import earnings_dates, econ_events

CFG = Path(__file__).parents[2] / "config"
TODAY = date(2026, 12, 8)  # Tuesday


async def test_earnings_dates_earliest_per_symbol_and_filtering():
    seen = []

    async def fetch(d):
        seen.append(d)
        rows = {date(2026, 12, 9): [{"symbol": "AAPL"}, {"symbol": "ZZZ"}],
                date(2026, 12, 11): [{"symbol": "AAPL"}, {"symbol": "msft"}]}
        return {"data": {"rows": rows.get(d, [])}}

    out = await earnings_dates(["AAPL", "MSFT"], today=TODAY, fetch=fetch)
    assert out == {"AAPL": date(2026, 12, 9), "MSFT": date(2026, 12, 11)}
    assert len(seen) == 11 and seen[0] == TODAY and date(2026, 12, 12) not in seen  # sessions only


async def test_earnings_dates_fail_soft():
    async def fetch(d):
        if d.day % 2:
            raise TimeoutError("x")
        return {"data": None}  # shape drift

    assert await earnings_dates(["AAPL"], today=TODAY, fetch=fetch) == {}


async def test_econ_events_window(tmp_path):
    (tmp_path / "econ_calendar.yaml").write_text(
        "- {date: 2026-12-08, event: CPI}\n- {date: 2026-12-10, event: FOMC decision}\n"
        "- {date: 2026-12-11, event: NFP}\n")
    assert await econ_events(TODAY, cfg_dir=tmp_path) == ["2026-12-08 CPI", "2026-12-10 FOMC decision"]


async def test_econ_events_missing_or_bad_file(tmp_path):
    assert await econ_events(TODAY, cfg_dir=tmp_path) == []
    (tmp_path / "econ_calendar.yaml").write_text("{{{ not yaml")
    assert await econ_events(TODAY, cfg_dir=tmp_path) == []


async def test_shipped_econ_calendar_parses():
    raw = yaml.safe_load((CFG / "econ_calendar.yaml").read_text())
    assert isinstance(raw, list) and len(raw) > 30
    for item in raw:
        assert isinstance(item["date"], date) and str(item["event"]).strip()
    assert {i["date"].year for i in raw} == {2026, 2027}
    # window starting the day before the 2026-12-09 FOMC decision
    got = await econ_events(date(2026, 12, 8), cfg_dir=CFG)
    assert "2026-12-09 FOMC decision" in got


async def test_earnings_session_lookup_works_years_ahead():
    """Final review M1: the session list must not hit the default calendar bounds."""
    seen = []

    async def fetch(d):
        seen.append(d)
        return {"data": {"rows": [{"symbol": "AAPL"}]}}

    out = await earnings_dates(["AAPL"], today=date(2031, 6, 2), fetch=fetch)
    assert out == {"AAPL": date(2031, 6, 2)}
    assert len(seen) == 11


async def test_earnings_fetches_sessions_concurrently():
    """Nasdaq answers in 8-10 s: eleven requests one after another take minutes."""
    import asyncio
    import time

    async def slow(d):
        await asyncio.sleep(0.3)
        return {"data": {"rows": [{"symbol": "AAPL"}]}}

    t0 = time.monotonic()
    out = await earnings_dates(["AAPL"], today=TODAY, fetch=slow)
    assert time.monotonic() - t0 < 1.5
    assert out == {"AAPL": TODAY}


async def test_earnings_concurrent_still_keeps_the_earliest_date():
    import asyncio

    async def fetch(d):
        # The earliest day answers last: order of arrival must not decide the date.
        await asyncio.sleep(0.2 if d == TODAY else 0.0)
        return {"data": {"rows": [{"symbol": "AAPL"}]}}

    assert await earnings_dates(["AAPL"], today=TODAY, fetch=fetch) == {"AAPL": TODAY}


async def test_earnings_one_failed_day_does_not_lose_the_others():
    async def fetch(d):
        if d == TODAY:
            raise TimeoutError()
        return {"data": {"rows": [{"symbol": "AAPL"}]}}

    out = await earnings_dates(["AAPL"], today=TODAY, fetch=fetch)
    assert "AAPL" in out and out["AAPL"] > TODAY


def test_nasdaq_client_timeout_outlasts_nasdaqs_response_time():
    from pm_agent.data import calendars
    assert calendars.NASDAQ_TIMEOUT_S >= 20  # measured 8-10 s per request, 2026-12-14


async def test_earnings_result_says_how_far_the_calendar_was_checked():
    out = await earnings_dates(["AAPL"], today=TODAY,
                               fetch=lambda d: _rows(d, {}))
    assert out.through == date(2026, 12, 22)  # the last of the 10 sessions after today


async def test_earnings_through_is_none_when_every_day_failed():
    async def fetch(d):
        raise TimeoutError("x")

    out = await earnings_dates(["AAPL"], today=TODAY, fetch=fetch)
    assert out == {} and out.through is None


async def test_earnings_through_stops_at_the_last_day_that_answered():
    async def fetch(d):
        if d > date(2026, 12, 12):
            raise TimeoutError("x")
        return {"data": {"rows": []}}

    out = await earnings_dates(["AAPL"], today=TODAY, fetch=fetch)
    assert out.through == date(2026, 12, 11)  # Friday: the last session that answered


async def _rows(d, rows):
    return {"data": {"rows": rows.get(d, [])}}
