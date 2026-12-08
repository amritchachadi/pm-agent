import asyncio
from types import SimpleNamespace

import pytest
from ib_async import Index, Stock

import pm_agent.broker.ib as ibmod
from pm_agent.broker.ib import IBBroker
from pm_agent.config import Mandate
from tests.broker.test_ib_unit import StubIB


async def test_bars_ind_qualifies_an_index_contract():
    qualified = []

    class IB(StubIB):
        async def qualifyContractsAsync(self, c):
            qualified.append(c)
            c.conId = 1
            return [c]

        async def reqHistoricalDataAsync(self, c, **kw):
            return [SimpleNamespace(date="2026-12-07", open=1, high=2, low=1, close=1.5, volume=-1)]

    b = IBBroker(Mandate(mode="paper"), ib=IB())
    df = await b.bars("VIX", 5, kind="IND")
    await b.bars("AAPL", 5)
    assert isinstance(qualified[0], Index) and qualified[0].exchange == "CBOE"
    assert isinstance(qualified[1], Stock) and df["close"].iloc[-1] == 1.5


async def test_bars_times_out_instead_of_hanging(monkeypatch):
    monkeypatch.setattr(ibmod, "HIST_TIMEOUT_S", 0.05)

    class IB(StubIB):
        async def qualifyContractsAsync(self, c):
            c.conId = 1
            return [c]

        async def reqHistoricalDataAsync(self, c, **kw):
            await asyncio.Event().wait()

    b = IBBroker(Mandate(mode="paper"), ib=IB())
    with pytest.raises(asyncio.TimeoutError):
        await b.bars("VIX", 5, kind="IND")
