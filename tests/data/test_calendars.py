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
