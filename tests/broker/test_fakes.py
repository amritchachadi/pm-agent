"""FakeBroker behaves like the Broker Protocol promises (later tasks rely on it)."""

from datetime import UTC, datetime

import pytest

from pm_agent.broker.base import AccountSafetyError, Broker
from pm_agent.config import Mandate
from pm_agent.models import Instrument, Proposal
from tests.fakes import FakeBroker

NOW = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
STK = Instrument(kind="STK", symbol="AAPL")


def prop(**kw) -> Proposal:
    base = dict(
        id="abc", created_at=NOW, kind="entry", instrument=STK, side="BUY", qty=10,
        limit_price=100.0, stop_price=95.0, max_loss_usd=50.0, exposure_usd=1000.0,
        memo=None, verdict=None, regime="neutral",
    )
    base.update(kw)
    return Proposal(**base)


def test_fake_satisfies_protocol():
    assert isinstance(FakeBroker(), Broker)


async def test_connect_checks_account():
    fb = FakeBroker(account="U9", mandate=Mandate())
    with pytest.raises(AccountSafetyError):
        await fb.connect()
    assert await FakeBroker().connect() == "DU123"


async def test_quotes_nav_and_defaults():
    fb = FakeBroker(nav=5000.0)
    fb.set_quote(STK, bid=99.9, ask=100.1)
    q = await fb.quote(STK)
    assert q.mid == pytest.approx(100.0)
    other = await fb.quote(Instrument(kind="STK", symbol="X"))
    assert other.bid is None and other.ask is None
    assert await fb.nav_usd() == 5000.0


async def test_entry_bracket_fill_and_exit():
    fb = FakeBroker()
    fills = []

    async def on_fill(ev):
        fills.append(ev)

    fb.on_fill(on_fill)
    entry_id, stop_id = await fb.place_entry(prop())
    kinds = {(o.ib_order_id, o.kind, o.order_ref) for o in await fb.open_orders()}
    assert kinds == {(entry_id, "entry", "pm-abc"), (stop_id, "stop", "pm-abc")}

    await fb.emit_fill(entry_id, qty=6, price=100.0)
    assert fills[-1].cum_qty == 6 and fills[-1].kind == "entry"
    (pos,) = await fb.positions()
    assert pos.qty == 6 and pos.instrument == STK
    assert pos.risk_usd == pytest.approx(6 * 5.0)  # stop distance, not market value

    await fb.modify_stop_qty(stop_id, 6)
    assert fb.stop_qty_changes == [(stop_id, 6)]
    await fb.cancel(entry_id)
    assert fb.cancelled == [entry_id]

    (exit_id,) = await fb.place_exit(prop(id="x1", kind="exit", side="SELL", qty=6,
                                          stop_price=None, limit_price=101.0))
    assert stop_id in fb.cancelled  # working stop cancelled first
    await fb.emit_fill(exit_id, qty=6, price=101.0)
    assert await fb.positions() == [] and await fb.open_orders() == []
    assert [p.id for p in fb.placed_entries] == ["abc"]
    assert [p.id for p in fb.placed_exits] == ["x1"]


async def test_disconnect_and_failures():
    fb = FakeBroker()
    hits = []

    async def on_disc():
        hits.append(1)

    fb.on_disconnect(on_disc)
    await fb.connect()
    await fb.emit_disconnect()
    assert hits == [1] and not fb.is_connected()

    fb.fail_next_place = RuntimeError("rejected")
    with pytest.raises(RuntimeError):
        await fb.place_entry(prop())
    assert fb.placed_entries == []
