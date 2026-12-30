"""The volatility log runs after the journal job."""

import pytest

from tests.test_app import FakeClock, make_app, ny


async def test_volatility_log_follows_the_journal_even_when_it_fails(tmp_path, monkeypatch):
    app = make_app(tmp_path, FakeClock(ny(2026, 12, 8, 16, 30)))
    seen: list = []

    async def journal():
        seen.append("journal")
        raise RuntimeError("journal down")

    async def record(broker, store, symbols):
        seen.append((broker is app.broker, store is app.store, "AAPL" in symbols))

    monkeypatch.setattr(app.cycle, "journal", journal)
    monkeypatch.setattr("pm_agent.research.vol_log.record", record)
    with pytest.raises(RuntimeError, match="journal down"):
        await app.jobs["journal"]()
    assert seen == ["journal", (True, True, True)]
