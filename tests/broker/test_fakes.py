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

    exit_id, new_stop = await fb.place_exit(prop(id="x1", kind="exit", side="SELL", qty=6,
                                                 stop_price=None, limit_price=101.0))
    assert stop_id in fb.cancelled  # working stop cancelled first
    assert fb.oca_exits == [(exit_id, new_stop, "oca-x1")]
    assert fb.order(new_stop).qty == 6 and fb.order(new_stop).order_ref == "pm-abc"
    await fb.emit_fill(exit_id, qty=6, price=101.0)  # OCA removes the stop too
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


async def _held(fb, qty=10):
    entry_id, stop_id = await fb.place_entry(prop(qty=qty))
    await fb.emit_fill(entry_id, qty=qty, price=100.0)
    return stop_id


EXIT = {"id": "x1", "kind": "exit", "side": "SELL", "qty": 10, "stop_price": None,
        "limit_price": 101.0}


async def test_manual_orders_are_never_touched():
    from pm_agent.broker.base import OpenOrder

    fb = FakeBroker()
    fb.add_open_order(OpenOrder(order_ref="", ib_order_id=50, instrument=STK, side="SELL",
                                qty=1, filled=0, kind="entry", price=90.0))
    with pytest.raises(PermissionError):
        await fb.cancel(50)
    with pytest.raises(PermissionError):
        await fb.modify_stop_qty(50, 1)
    assert fb.cancelled == [] and fb.stop_qty_changes == []


async def test_duplicate_entry_refused():
    fb = FakeBroker()
    await fb.place_entry(prop())
    with pytest.raises(RuntimeError):
        await fb.place_entry(prop())
    assert len(fb.placed_entries) == 1


async def test_stop_cannot_fill_before_parent():
    fb = FakeBroker()
    _, stop_id = await fb.place_entry(prop())
    with pytest.raises(RuntimeError):
        await fb.emit_fill(stop_id, qty=10, price=95.0)


async def test_exit_aborted_when_cancel_never_confirms():
    from pm_agent.broker.base import ExitAborted

    fb = FakeBroker()
    stop_id = await _held(fb)
    fb.stop_cancel_confirms = False
    with pytest.raises(ExitAborted):
        await fb.place_exit(prop(**EXIT))
    assert fb.placed_exits == [] and fb.cancelled == [] and fb.order(stop_id).kind == "stop"


async def test_exit_aborted_when_stop_has_fill():
    from pm_agent.broker.base import ExitAborted

    fb = FakeBroker()
    stop_id = await _held(fb)
    await fb.emit_fill(stop_id, qty=3, price=95.0)
    with pytest.raises(ExitAborted):
        await fb.place_exit(prop(**{**EXIT, "qty": 7}))
    assert fb.placed_exits == []


async def test_trim_keeps_full_stop_and_oca_reduces_it():
    fb = FakeBroker(trims_enabled=True)
    await _held(fb)
    exit_id, stop_id = await fb.place_exit(prop(**{**EXIT, "kind": "trim", "qty": 4}))
    assert fb.order(stop_id).qty == 10
    await fb.emit_fill(exit_id, qty=4, price=101.0)
    assert fb.order(stop_id).qty == 6
    (pos,) = await fb.positions()
    assert pos.qty == 6


async def test_exit_without_stop_is_single_order():
    fb = FakeBroker()
    (entry_id,) = await fb.place_entry(prop(stop_price=None))
    await fb.emit_fill(entry_id, qty=10, price=100.0)
    assert len(await fb.place_exit(prop(**EXIT))) == 1 and fb.oca_exits == []


async def test_place_stop_rearms():
    fb = FakeBroker()
    entry_id, stop_id = await fb.place_entry(prop())
    await fb.emit_fill(entry_id, qty=6, price=100.0)
    await fb.cancel(entry_id)
    await fb.cancel(stop_id)
    new = await fb.place_stop("pm-abc", STK, 6, 95.0)
    o = fb.order(new)
    assert (o.kind, o.side, o.qty, o.price, o.order_ref) == ("stop", "SELL", 6, 95.0, "pm-abc")
    assert fb.placed_stops == [("pm-abc", new)]
    with pytest.raises(RuntimeError):
        await fb.place_stop("pm-abc", STK, 6, 95.0)
    with pytest.raises(LookupError):
        await fb.place_stop("pm-zzz", Instrument(kind="STK", symbol="MSFT"), 1, 9.0)


async def test_trims_disabled_by_default():
    from pm_agent.broker.base import ExitAborted

    fb = FakeBroker()
    stop_id = await _held(fb)
    with pytest.raises(ExitAborted, match="trims disabled"):
        await fb.place_exit(prop(**{**EXIT, "kind": "trim", "qty": 4}))
    assert fb.placed_exits == [] and fb.order(stop_id).qty == 10


async def test_exit_with_manual_shares_protects_agent_qty_only():
    from pm_agent.broker.base import ExitAborted
    from pm_agent.models import Position

    fb = FakeBroker()
    await _held(fb)
    fb.add_position(Position(instrument=STK, qty=15, avg_cost=100, market_value_usd=1500,
                             risk_usd=1500))  # 5 manual shares on top of the agent's 10
    with pytest.raises(ExitAborted):
        await fb.place_exit(prop(**{**EXIT, "qty": 15}))
    exit_id, stop_id = await fb.place_exit(prop(**EXIT))
    assert fb.order(stop_id).qty == 10
    with pytest.raises(ValueError):
        await fb.place_stop("pm-other", STK, 6, 95.0)
    assert await fb.place_stop("pm-other", STK, 5, 95.0)


async def test_executions_replay_fills_including_undelivered():
    fb = FakeBroker()
    seen = []

    async def cb(ev):
        seen.append(ev)

    fb.on_fill(cb)
    entry_id, _ = await fb.place_entry(prop())
    t0 = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
    t1 = datetime(2026, 12, 8, 16, 0, tzinfo=UTC)
    a = await fb.emit_fill(entry_id, qty=4, price=100.0, ts=t0)
    b = await fb.emit_fill(entry_id, qty=6, price=100.5, ts=t1, deliver=False)  # while down
    assert seen == [a]
    assert await fb.executions(None) == [a, b]
    assert await fb.executions(t1) == [b]
    assert (b.cum_qty, b.kind, b.order_ref) == (10.0, "entry", "pm-abc")
