"""The daily volatility log: record only, never raises, no effect on the agent."""

import asyncio
import logging

import numpy as np
import pandas as pd
import pytest

from pm_agent.research import vol_log
from pm_agent.research.forecast_eval import log_har_year, trailing
from pm_agent.store.db import Store
from tests.fakes import FakeBroker

SYMS = ["AAA", "BBB", "CCC"]


def closes(n=400) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    r = rng.normal(0, [0.01, 0.02, 0.03], (n, 3))
    return pd.DataFrame(100 * np.exp(r.cumsum(axis=0)), columns=SYMS,
                        index=pd.bdate_range(end="2026-12-23", periods=n))


def broker(c: pd.DataFrame) -> FakeBroker:
    b = FakeBroker()
    for s in c:
        b.set_bars(s, pd.DataFrame({k: c[s] for k in ("open", "high", "low", "close")}
                                   | {"volume": 1e6}))
    return b


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "pm.sqlite")
    yield s
    s.close()


async def test_records_the_tested_forecasts_and_implied_vol_in_percent(store):
    c = closes()
    b = broker(c)
    b.ivs = {"AAA": 17.5}
    await vol_log.record(b, store, SYMS)
    (ev,) = store.list_events("vol_forecast")
    assert ev["date"] == "2026-12-23"
    assert ev["horizon"] == 20
    assert set(ev["symbols"]) == set(SYMS)
    a = ev["symbols"]["AAA"]
    assert a["log_har_year"] == pytest.approx(log_har_year(c, 20)["AAA"].iloc[-1] * 100, abs=0.01)
    assert a["trailing"] == pytest.approx(trailing(c, 20)["AAA"].iloc[-1] * 100, abs=0.01)
    assert a["implied"] == 17.5
    assert ev["symbols"]["BBB"]["implied"] is None


async def test_symbol_without_a_bar_on_the_last_date_is_left_out(store):
    c = closes()
    b = broker(c)
    b.set_bars("CCC", b.bar_frames["CCC"].iloc[:-1])
    await vol_log.record(b, store, SYMS)
    (ev,) = store.list_events("vol_forecast")
    assert set(ev["symbols"]) == {"AAA", "BBB"}


async def test_short_history_records_implied_vol_and_null_regression(store):
    b = broker(closes(100))
    b.ivs = {"AAA": 17.5}
    await vol_log.record(b, store, SYMS)
    (ev,) = store.list_events("vol_forecast")
    assert ev["symbols"]["AAA"]["log_har_year"] is None
    assert ev["symbols"]["AAA"]["implied"] == 17.5


async def test_failed_implied_vol_does_not_lose_the_day(store):
    b = broker(closes())

    async def boom(symbol):
        raise ConnectionError("gateway down")

    b.implied_vol = boom
    await vol_log.record(b, store, SYMS)
    (ev,) = store.list_events("vol_forecast")
    assert ev["symbols"]["AAA"]["implied"] is None


async def test_any_error_is_logged_not_raised(store, caplog):
    with caplog.at_level(logging.WARNING):
        await vol_log.record(FakeBroker(), store, SYMS)  # no bars at all
    assert store.list_events("vol_forecast") == []
    assert "volatility log" in caplog.text


async def test_a_stuck_broker_is_given_up_on(store, monkeypatch, caplog):
    monkeypatch.setattr(vol_log, "TIMEOUT_S", 0.05)
    b = broker(closes())

    async def hang(symbol):
        await asyncio.sleep(60)

    b.implied_vol = hang
    await asyncio.wait_for(vol_log.record(b, store, SYMS), 5)
    assert "volatility log" in caplog.text
