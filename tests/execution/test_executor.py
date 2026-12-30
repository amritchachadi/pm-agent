import asyncio
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest

from pm_agent.broker.base import ExitAborted, FillEvent, OpenOrder, OrderUpdate
from pm_agent.config import Limits, Mandate, Schedule, Settings
from pm_agent.execution.executor import Executor, expiry_close_id
from pm_agent.models import Instrument, OptionLeg, Position, Proposal
from pm_agent.store import Store
from tests.fakes import FakeBroker

NOW = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
STK = Instrument(kind="STK", symbol="AAPL", multiplier=1.0)
EXP = date(2026, 12, 15)  # 5 XNYS sessions after 2026-12-08, 1 after 2026-12-14
OPT = Instrument(kind="OPT", symbol="MSFT", multiplier=100.0,
                 legs=(OptionLeg(right="C", strike=400, expiry=EXP, ratio=1),))
LEG_LONG = Instrument(kind="OPT", symbol="QQQ", multiplier=100.0,
                      legs=(OptionLeg(right="C", strike=500, expiry=EXP, ratio=1),))
LEG_SHORT = Instrument(kind="OPT", symbol="QQQ", multiplier=100.0,
                       legs=(OptionLeg(right="C", strike=510, expiry=EXP, ratio=1),))
SPREAD = Instrument(kind="SPREAD", symbol="QQQ", multiplier=100.0,
                    legs=(OptionLeg(right="C", strike=500, expiry=EXP, ratio=1),
                          OptionLeg(right="C", strike=510, expiry=EXP, ratio=-1)))


class Crash(BaseException):
    """Simulated process death: not an Exception, so nothing in the executor catches it."""


class Notes:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.texts: list[str] = []

    async def send_proposal(self, p: Proposal) -> None:  # pragma: no cover - unused
        raise AssertionError("executor never sends proposals itself")

    async def send(self, text: str) -> None:
        self.texts.append(text)
        if self.fail:
            raise RuntimeError("telegram down")

    def joined(self) -> str:
        return "\n".join(self.texts)


class Env:
    def __init__(self, mode: str = "paper", notes_fail: bool = False) -> None:
        self.store = Store(":memory:")
        self.broker = FakeBroker()
        self.notes = Notes(fail=notes_fail)
        self.submitted: list[Proposal] = []
        self.settings = Settings(mandate=Mandate(mode=mode), limits=Limits(),
                                 schedule=Schedule(), watchlist=[])
        self.now = NOW

        async def submit(p: Proposal) -> None:  # stands in for Approvals.submit
            p = p.model_copy(update={"state": "pending"})
            self.store.save_proposal(p)
            self.submitted.append(p)

        self.submit = submit
        self.ex = self.new_executor()
        self.broker.on_fill(self.ex.on_fill)  # as wired in production (Task 12)

    def new_executor(self) -> Executor:
        ex = Executor(self.broker, self.store, self.notes, self.settings, self.submit,
                      lambda: self.now)
        ex.cancel_timeout_s = 0.3
        return ex

    async def seed_fill(self, p: Proposal, qty: float, kind: str = "entry",
                        order: int = 900) -> None:
        """Record a fill of ``p`` as the broker callback would (orders placed earlier)."""
        await self.ex.on_fill(FillEvent(order_ref=p.order_ref, ib_order_id=order,
                                        qty=float(qty), cum_qty=float(qty), price=2.0,
                                        ts=NOW, kind=kind))  # type: ignore[arg-type]

    def option_position(self, inst: Instrument, qty: float) -> None:
        self.broker.add_position(Position(instrument=inst, qty=qty, avg_cost=2.0,
                                          market_value_usd=qty * 200.0,
                                          risk_usd=abs(qty) * 200.0))

    def add(self, state: str = "approved", **kw) -> Proposal:
        d = dict(created_at=NOW, kind="entry", instrument=STK, side="BUY", qty=10,
                 limit_price=100.0, stop_price=95.0, max_loss_usd=50.0,
                 exposure_usd=1000.0, memo=None, verdict=None, regime="risk_on")
        d.update(kw)
        p = Proposal(**d, state=state)
        self.store.save_proposal(p)
        return p

    def state(self, p: Proposal) -> str:
        return self.store.get_proposal(p.id).state

    def state_of(self, proposal_id: str) -> str:
        return self.store.get_proposal(proposal_id).state

    def events(self, kind: str) -> list[dict]:
        return self.store.list_events(kind)

    def last_note(self, p: Proposal) -> str:
        return [e for e in self.events("transition") if e["id"] == p.id][-1]["note"]

    async def orders(self, ref: str, kind: str | None = None) -> list[OpenOrder]:
        return [o for o in await self.broker.open_orders()
                if o.order_ref == ref and (kind is None or o.kind == kind)]

    async def filled_stock_entry(self, qty: int = 10) -> tuple[Proposal, int]:
        """An executed and fully filled STK entry; returns (proposal, stop id)."""
        p = self.add(qty=qty)
        await self.ex.execute(p.id)
        entry_id, stop_id = (o.ib_order_id for o in
                             sorted(await self.orders(p.order_ref), key=lambda o: o.ib_order_id))
        await self.broker.emit_fill(entry_id, qty=qty, price=100.0)
        return p, stop_id


@pytest.fixture
def env() -> Env:
    e = Env()
    e.broker.set_quote(OPT, bid=1.9, ask=2.1)
    e.broker.set_quote(SPREAD, bid=3.0, ask=3.4)
    return e


# --- brief tests -------------------------------------------------------------------------

async def test_execute_requires_approved(env):
    p = env.add(state="pending")
    await env.ex.execute(p.id)
    assert env.broker.placed_entries == []
    assert env.state(p) == "pending"
    await env.ex.execute("no-such-id")  # missing proposal: nothing happens
    assert env.broker.placed_entries == []


async def test_execute_is_idempotent_on_order_ref(env):
    p = env.add()
    real_place = env.broker.place_entry

    async def place_then_crash(q: Proposal) -> list[int]:
        await real_place(q)
        raise Crash()  # process dies after IB accepted the orders, before "working"

    env.broker.place_entry = place_then_crash  # type: ignore[method-assign]
    with pytest.raises(Crash):
        await env.ex.execute(p.id)
    assert env.state(p) == "executing"

    # Restart: fresh executor; recovery puts the proposal back into an executable state
    # (through the store's compare-and-set), and execution is retried.
    env.broker.place_entry = real_place  # type: ignore[method-assign]
    assert env.store.transition(p.id, {"executing"}, "approved", note="restart recovery")
    await env.new_executor().execute(p.id)

    assert len(env.broker.placed_entries) == 1
    assert sorted(o.kind for o in await env.orders(p.order_ref)) == ["entry", "stop"]
    assert env.state(p) == "working"
    assert env.events("order_adopted")[0]["id"] == p.id


async def test_dry_run_places_nothing():
    e = Env(mode="dry_run")
    e.broker.mandate = e.settings.mandate  # broker refuses order calls in dry_run too
    p = e.add()
    await e.ex.execute(p.id)
    assert e.broker.placed_entries == [] and await e.broker.open_orders() == []
    assert e.state(p) == "cancelled"
    assert e.last_note(p) == "dry_run"
    assert e.events("dry_run")[0]["id"] == p.id
    assert e.notes.texts == []  # not a failure: no notification


async def test_eod_cancel_resizes_stop_to_filled(env):
    p = env.add(qty=10)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    (stop,) = await env.orders(p.order_ref, "stop")
    await env.broker.emit_fill(entry.ib_order_id, qty=6, price=100.0)
    env.notes.texts.clear()

    await env.ex.eod_cancel()

    assert entry.ib_order_id in env.broker.cancelled
    assert env.broker.stop_qty_changes == [(stop.ib_order_id, 6)]
    assert env.broker.order(stop.ib_order_id).qty == 6
    assert env.state(p) == "cancelled"
    assert env.last_note(p) == "partial 6/10"
    assert "AAPL" in env.notes.joined()


async def test_expiry_proposes_then_forces(env):
    entry = env.add(state="filled", instrument=OPT, qty=2, limit_price=2.0, stop_price=None,
                    max_loss_usd=400.0, exposure_usd=400.0)
    await env.seed_fill(entry, 2)
    env.option_position(OPT, 2)
    env.notes.texts.clear()

    await env.ex.expiry_sweep(date(2026, 12, 8))  # 5 trading days left: propose
    (prop,) = env.submitted
    assert prop.id == expiry_close_id(OPT)
    assert (prop.kind, prop.side, prop.qty, prop.instrument) == ("expiry_close", "SELL", 2, OPT)
    assert prop.limit_price == pytest.approx(2.0)
    assert env.broker.placed_exits == []

    await env.ex.expiry_sweep(date(2026, 12, 8))  # idempotent
    await env.ex.expiry_sweep(date(2026, 12, 9))
    assert len(env.submitted) == 1

    # Owner never approved; it expired. One trading day left: close automatically.
    assert env.store.transition(prop.id, {"pending"}, "expired", note="approval timeout")
    await env.ex.expiry_sweep(date(2026, 12, 14))
    (placed,) = env.broker.placed_exits
    assert (placed.id, placed.kind, placed.side, placed.qty) == (prop.id, "expiry_close", "SELL", 2)
    assert placed.limit_price == pytest.approx(1.9)  # marketable: the bid
    assert env.state(prop) == "working"
    assert env.events("auto_close_exception")[0]["id"] == prop.id
    assert "MSFT" in env.notes.joined() and "auto" in env.notes.joined().lower()

    await env.ex.expiry_sweep(date(2026, 12, 14))  # forced once only
    assert len(env.broker.placed_exits) == 1


# --- execute --------------------------------------------------------------------------------

async def test_execute_entry_places_bracket_and_goes_working(env):
    p = env.add()
    await env.ex.execute(p.id)
    assert [x.id for x in env.broker.placed_entries] == [p.id]
    assert env.state(p) == "working"
    await env.ex.execute(p.id)  # second call: not approved any more
    assert len(env.broker.placed_entries) == 1
    assert env.notes.texts == []


async def test_execute_adopts_existing_exit_order(env):
    p = env.add(kind="exit", side="SELL", stop_price=None)
    env.broker.add_open_order(OpenOrder(order_ref=p.order_ref, ib_order_id=50, instrument=STK,
                                        side="SELL", qty=10, filled=0, kind="exit", price=100.0))
    await env.ex.execute(p.id)
    assert env.broker.placed_exits == []
    assert env.state(p) == "working"


async def test_execute_place_error_marks_failed_and_notifies(env):
    p = env.add()
    env.broker.fail_next_place = RuntimeError("gateway said no")
    await env.ex.execute(p.id)
    assert env.state(p) == "failed"
    assert "gateway said no" in env.last_note(p)
    assert "gateway said no" in env.notes.joined()


async def test_notify_failure_never_raises():
    e = Env(notes_fail=True)
    p = e.add()
    e.broker.fail_next_place = RuntimeError("boom")
    await e.ex.execute(p.id)  # notifier raises inside; execute must not
    assert e.state(p) == "failed"
    assert e.notes.texts  # it was attempted


async def test_adjust_stop_is_not_executed(env):
    p = env.add(kind="adjust_stop", side="SELL")
    await env.ex.execute(p.id)
    assert env.state(p) == "failed"
    assert env.broker.placed_exits == [] and env.broker.placed_entries == []


# --- exits and ExitAborted ----------------------------------------------------------------

async def test_execute_exit_places_protected_exit(env):
    entry, stop_id = await env.filled_stock_entry()
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x.id)
    assert [q.id for q in env.broker.placed_exits] == [x.id]
    assert env.state(x) == "working"
    # The broker's own cancel of the old stop is ours: no UNPROTECTED alarm for it.
    assert "UNPROTECTED" not in env.notes.joined()


async def test_exit_aborted_stop_still_live_fails_without_rearm(env):
    entry, stop_id = await env.filled_stock_entry()
    env.broker.stop_cancel_confirms = False
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x.id)
    assert env.state(x) == "failed"
    assert "not confirmed" in env.last_note(x)
    assert "not confirmed" in env.notes.joined()
    assert env.broker.placed_stops == []
    assert env.broker.order(stop_id).kind == "stop"  # untouched, still live


async def test_late_cancel_after_aborted_exit_rearms(env):
    """The unconfirmed cancel lands after the executor saw the stop still live."""
    entry, stop_id = await env.filled_stock_entry()
    env.broker.on_order_status(env.ex.on_order_status)
    env.broker.stop_cancel_confirms = False
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x.id)
    assert env.broker.placed_stops == []
    await env.broker.emit_order_status(stop_id, "Cancelled")
    assert len(env.broker.placed_stops) == 1
    assert "UNPROTECTED AAPL" in env.notes.joined()


async def test_exit_place_error_keeps_stop_alarm_armed(env):
    entry, stop_id = await env.filled_stock_entry()
    env.broker.on_order_status(env.ex.on_order_status)
    env.broker.fail_next_place = RuntimeError("contract not found")
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x.id)
    assert env.state(x) == "failed"
    await env.broker.emit_order_status(stop_id, "Cancelled")  # owner cancels it later
    assert len(env.broker.placed_stops) == 1


async def _working_trim(env) -> tuple[Proposal, int, int]:
    """A 10-share stock position with a 4-share trim working: (trim, exit id, stop id)."""
    await env.filled_stock_entry()
    env.broker.on_order_status(env.ex.on_order_status)
    t = env.add(kind="trim", side="SELL", qty=4, stop_price=None)
    await env.ex.execute(t.id)
    ((exit_id, stop_id, _),) = env.broker.oca_exits
    return t, exit_id, stop_id


async def test_trim_fill_leaves_the_rest_protected(env):
    t, exit_id, stop_id = await _working_trim(env)
    assert env.state(t) == "working" and env.broker.order(stop_id).qty == 10
    await env.broker.emit_fill(exit_id, qty=4, price=101.0)
    assert env.state(t) == "filled"
    assert env.broker.order(stop_id).qty == 6
    assert env.broker.placed_stops == []


async def test_trim_that_cancels_the_whole_stop_is_rearmed(env):
    """IB may reduce OCA siblings proportionally: a fully filled trim would then cancel
    the stop although shares are still held."""
    t, exit_id, stop_id = await _working_trim(env)
    price = env.broker.order(stop_id).price
    ev = await env.broker.emit_fill(exit_id, qty=4, price=101.0, deliver=False)
    del env.broker._orders[stop_id]
    await env.ex.on_fill(ev)
    (stop,) = [o for o in await env.broker.open_orders() if o.kind == "stop"]
    assert (stop.qty, stop.price) == (6, price)


async def test_partial_trim_that_over_shrinks_the_stop_is_raised(env):
    t, exit_id, stop_id = await _working_trim(env)
    ev = await env.broker.emit_fill(exit_id, qty=2, price=101.0, deliver=False)
    env.broker._orders[stop_id] = replace(env.broker.order(stop_id), qty=5)  # half, not 2
    await env.ex.on_fill(ev)
    assert env.broker.order(stop_id).qty == 8


def _abort_after_cancelling_stop(broker: FakeBroker) -> None:
    """IB case: the stop cancel went through late / the replacement failed, so the
    exit is aborted but the old stop is gone."""

    async def place_exit(p: Proposal) -> list[int]:
        for o in list(await broker.open_orders()):
            if o.kind == "stop" and o.instrument == p.instrument:
                await broker.cancel(o.ib_order_id)
        raise ExitAborted("cancel of stop(s) not confirmed within 5s; exit not sent")

    broker.place_exit = place_exit  # type: ignore[method-assign]


async def test_exit_aborted_stop_gone_rearms(env):
    entry, stop_id = await env.filled_stock_entry()
    _abort_after_cancelling_stop(env.broker)
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x.id)
    assert env.state(x) == "failed"
    ((ref, new_id),) = env.broker.placed_stops
    assert ref == entry.order_ref
    new = env.broker.order(new_id)
    assert (new.qty, new.price, new.side) == (10, 95.0, "SELL")
    assert "UNPROTECTED" in env.notes.joined() and "re-armed" in env.notes.joined()


async def test_exit_aborted_rearm_failure_is_reported(env):
    entry, stop_id = await env.filled_stock_entry()
    _abort_after_cancelling_stop(env.broker)
    env.broker.fail_next_place = RuntimeError("no connection")
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x.id)
    assert env.state(x) == "failed"
    assert env.broker.placed_stops == []
    assert "UNPROTECTED" in env.notes.joined() and "re-arm failed" in env.notes.joined()


# --- on_order_status ------------------------------------------------------------------------

async def test_external_stop_cancel_rearms(env):
    entry, stop_id = await env.filled_stock_entry()
    env.broker.on_order_status(env.ex.on_order_status)
    await env.broker.emit_order_status(stop_id, "Cancelled")
    ((ref, new_id),) = env.broker.placed_stops
    assert ref == entry.order_ref
    assert (env.broker.order(new_id).qty, env.broker.order(new_id).price) == (10, 95.0)
    assert "UNPROTECTED AAPL" in env.notes.joined()


@pytest.mark.parametrize("status", ["ApiCancelled", "Inactive", "Rejected"])
async def test_stop_rejected_or_api_cancelled_rearms(env, status):
    entry, stop_id = await env.filled_stock_entry()
    env.broker.on_order_status(env.ex.on_order_status)
    await env.broker.emit_order_status(stop_id, status)
    assert len(env.broker.placed_stops) == 1


async def test_stop_status_ignored_for_own_cancel_manual_and_flat(env):
    env.broker.on_order_status(env.ex.on_order_status)
    # 1) Our own eod cancel of an unfilled bracket: no alarm.
    p = env.add()
    await env.ex.execute(p.id)
    (stop,) = await env.orders(p.order_ref, "stop")
    await env.ex.eod_cancel()
    # IB reports the child's cancel after the eod flow cancelled it.
    await env.ex.on_order_status(OrderUpdate(order_ref=p.order_ref, ib_order_id=stop.ib_order_id,
                                             status="Cancelled", filled=0, remaining=10,
                                             avg_fill_price=0, kind="stop"))
    # 2) A manual (owner) stop: never touched.
    env.broker.add_open_order(OpenOrder(order_ref="", ib_order_id=77, instrument=STK,
                                        side="SELL", qty=5, filled=0, kind="entry", price=90.0))
    await env.broker.emit_order_status(77, "Cancelled")
    # 3) Entry cancelled outside the agent at zero fill: child stop cancelled, nothing held.
    q = env.add()
    await env.ex.execute(q.id)
    (qstop,) = await env.orders(q.order_ref, "stop")
    await env.broker.emit_order_status(qstop.ib_order_id, "Cancelled")
    assert env.broker.placed_stops == []
    assert "UNPROTECTED" not in env.notes.joined()


async def test_oca_stop_cancel_after_full_exit_fill_is_not_rearmed(env):
    entry, stop_id = await env.filled_stock_entry()
    env.broker.on_order_status(env.ex.on_order_status)
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x.id)
    (exit_o,) = await env.orders(x.order_ref, "exit")
    (new_stop,) = await env.orders(entry.order_ref, "stop")
    # Position lags in IB: the OCA stop's cancel arrives before the portfolio update.
    await env.broker.emit_fill(exit_o.ib_order_id, qty=10, price=101.0, update_positions=False)
    assert env.state(x) == "filled"
    env.broker.add_open_order(new_stop)  # IB still lists it until the cancel lands
    await env.broker.emit_order_status(new_stop.ib_order_id, "Cancelled")
    assert env.broker.placed_stops == []
    assert "UNPROTECTED" not in env.notes.joined()


# --- on_fill -------------------------------------------------------------------------------

async def test_on_fill_partial_then_full(env):
    p = env.add(qty=10)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    await env.broker.emit_fill(entry.ib_order_id, qty=4, price=100.0)
    assert env.state(p) == "working"
    await env.broker.emit_fill(entry.ib_order_id, qty=6, price=100.0)
    assert env.state(p) == "filled"
    assert len(env.events("fill")) == 2
    assert "AAPL" in env.notes.joined()


async def test_on_fill_ignores_manual_orders(env):
    env.broker.add_open_order(OpenOrder(order_ref="", ib_order_id=88, instrument=STK,
                                        side="BUY", qty=5, filled=0, kind="entry", price=90.0))
    await env.broker.emit_fill(88, qty=5, price=90.0)
    assert env.events("fill") == [] and env.notes.texts == []


# --- eod_cancel ----------------------------------------------------------------------------

async def test_eod_cancel_unfilled_cancels_entry_and_stop(env):
    p = env.add()
    await env.ex.execute(p.id)
    ids = {o.ib_order_id for o in await env.orders(p.order_ref)}
    await env.ex.eod_cancel()
    assert set(env.broker.cancelled) == ids
    assert await env.orders(p.order_ref) == []
    assert env.state(p) == "cancelled"
    assert env.broker.placed_stops == []


async def test_eod_cancel_partial_with_stop_gone_rearms(env):
    p = env.add(qty=10)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    (stop,) = await env.orders(p.order_ref, "stop")
    await env.broker.emit_fill(entry.ib_order_id, qty=6, price=100.0)
    real_cancel = env.broker.cancel

    async def cancel_cascades(oid: int) -> None:  # bracket child dies with the parent
        await real_cancel(oid)
        if oid == entry.ib_order_id:
            await real_cancel(stop.ib_order_id)

    env.broker.cancel = cancel_cascades  # type: ignore[method-assign]
    await env.ex.eod_cancel()
    ((ref, new_id),) = env.broker.placed_stops
    assert ref == p.order_ref
    assert (env.broker.order(new_id).qty, env.broker.order(new_id).price) == (6, 95.0)
    assert env.state(p) == "cancelled" and env.last_note(p) == "partial 6/10"


async def test_eod_cancel_leaves_filled_and_other_states(env):
    p, stop_id = await env.filled_stock_entry()
    pending = env.add(state="pending")
    await env.ex.eod_cancel()
    assert env.broker.cancelled == []
    assert env.state(pending) == "pending"


# --- expiry_sweep ---------------------------------------------------------------------------

async def test_expiry_outside_window_and_non_options_ignored(env):
    far = Instrument(kind="OPT", symbol="MSFT", multiplier=100.0,
                     legs=(OptionLeg(right="C", strike=400, expiry=date(2026, 12, 16), ratio=1),))
    far_entry = env.add(state="filled", instrument=far, qty=1, stop_price=None,
                        limit_price=2.0)
    await env.seed_fill(far_entry, 1)
    env.option_position(far, 1)
    p, _ = await env.filled_stock_entry()
    await env.ex.expiry_sweep(date(2026, 12, 8))  # 6 sessions left; stock never
    assert env.submitted == []


async def test_expiry_ignores_owner_manual_option(env):
    env.broker.add_position(Position(instrument=OPT, qty=3, avg_cost=2.0,
                                     market_value_usd=600.0, risk_usd=600.0))
    await env.ex.expiry_sweep(date(2026, 12, 14))
    assert env.submitted == [] and env.broker.placed_exits == []


async def test_expiry_force_without_prior_proposal_and_spread(env):
    entry = env.add(state="filled", instrument=SPREAD, qty=1, limit_price=3.2, stop_price=None,
                    max_loss_usd=320.0, exposure_usd=320.0)
    await env.seed_fill(entry, 1)
    env.broker.add_position(Position(instrument=LEG_LONG, qty=1, avg_cost=5.0,
                                     market_value_usd=500.0, risk_usd=500.0))
    env.broker.add_position(Position(instrument=LEG_SHORT, qty=-1, avg_cost=1.8,
                                     market_value_usd=-180.0, risk_usd=180.0))
    await env.ex.expiry_sweep(date(2026, 12, 14))
    (placed,) = env.broker.placed_exits
    assert placed.id == expiry_close_id(SPREAD)
    assert (placed.instrument, placed.side, placed.qty) == (SPREAD, "SELL", 1)
    assert placed.limit_price == pytest.approx(3.0)
    assert env.events("auto_close_exception")
    assert env.submitted == []  # forced directly, not put up for approval


async def test_expiry_force_respects_approved_in_flight(env):
    entry = env.add(state="filled", instrument=OPT, qty=2, limit_price=2.0, stop_price=None)
    await env.seed_fill(entry, 2)
    env.option_position(OPT, 2)
    await env.ex.expiry_sweep(date(2026, 12, 8))
    (prop,) = env.submitted
    assert env.store.transition(prop.id, {"pending"}, "approved", note="owner approved")
    await env.ex.execute(prop.id)
    assert env.state(prop) == "working"
    await env.ex.expiry_sweep(date(2026, 12, 14))
    assert len(env.broker.placed_exits) == 1
    assert env.events("auto_close_exception") == []


async def test_expiry_force_in_dry_run_places_nothing():
    e = Env(mode="dry_run")
    e.broker.mandate = e.settings.mandate
    e.broker.set_quote(OPT, bid=1.9, ask=2.1)
    entry = e.add(state="filled", instrument=OPT, qty=2, limit_price=2.0, stop_price=None)
    await e.seed_fill(entry, 2)
    e.option_position(OPT, 2)
    await e.ex.expiry_sweep(date(2026, 12, 14))
    assert e.broker.placed_exits == []


# --- fix round 1 ---------------------------------------------------------------------------

async def test_expiry_never_closes_manual_with_zero_fill_cancelled_entry(env):
    env.add(state="cancelled", instrument=OPT, qty=2, limit_price=2.0, stop_price=None)
    env.option_position(OPT, 3)  # the owner's own contracts
    await env.ex.expiry_sweep(date(2026, 12, 8))
    await env.ex.expiry_sweep(date(2026, 12, 14))
    assert env.submitted == [] and env.broker.placed_exits == []


async def test_expiry_never_closes_manual_after_agent_exited(env):
    entry = env.add(state="filled", instrument=OPT, qty=2, limit_price=2.0, stop_price=None)
    await env.seed_fill(entry, 2)
    x = env.add(state="filled", kind="exit", instrument=OPT, side="SELL", qty=2,
                limit_price=2.0, stop_price=None)
    await env.seed_fill(x, 2, kind="exit", order=901)
    env.option_position(OPT, 3)  # only the owner's contracts remain
    await env.ex.expiry_sweep(date(2026, 12, 14))
    assert env.broker.placed_exits == []


async def test_expiry_closes_only_agent_part_of_partial_fill(env):
    entry = env.add(state="cancelled", instrument=OPT, qty=5, limit_price=2.0, stop_price=None)
    await env.seed_fill(entry, 2)
    env.option_position(OPT, 5)  # 2 agent + 3 owner
    await env.ex.expiry_sweep(date(2026, 12, 14))
    (placed,) = env.broker.placed_exits
    assert (placed.side, placed.qty) == ("SELL", 2)


async def test_eod_fill_during_cancel_resizes_stop_not_cancels(env):
    p = env.add(qty=10)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    (stop,) = await env.orders(p.order_ref, "stop")
    env.broker.fill_during_cancel[entry.ib_order_id] = (4, 100.0)  # snapshot said 0 filled
    await env.ex.eod_cancel()
    assert stop.ib_order_id not in env.broker.cancelled
    assert env.broker.order(stop.ib_order_id).qty == 4
    assert env.state(p) == "cancelled" and env.last_note(p) == "partial 4/10"


async def test_eod_full_fill_during_cancel_keeps_stop(env):
    env.broker.on_order_status(env.ex.on_order_status)
    p = env.add(qty=10)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    (stop,) = await env.orders(p.order_ref, "stop")
    env.broker.fill_during_cancel[entry.ib_order_id] = (10, 100.0)
    await env.ex.eod_cancel()
    assert stop.ib_order_id not in env.broker.cancelled
    assert env.broker.order(stop.ib_order_id).qty == 10
    assert env.state(p) == "filled"
    # Its later loss is still an alarm: it was never marked as our own cancel.
    await env.broker.emit_order_status(stop.ib_order_id, "Cancelled")
    assert len(env.broker.placed_stops) == 1


async def test_no_rearm_over_manual_shares_after_unfilled_bracket_cancel(env):
    env.broker.on_order_status(env.ex.on_order_status)
    env.broker.add_position(Position(instrument=STK, qty=10, avg_cost=90.0,
                                     market_value_usd=1000.0, risk_usd=1000.0))  # owner's
    p = env.add()
    await env.ex.execute(p.id)
    (stop,) = await env.orders(p.order_ref, "stop")
    await env.broker.emit_order_status(stop.ib_order_id, "Cancelled")  # owner cancels in TWS
    assert env.broker.placed_stops == []
    assert "UNPROTECTED" not in env.notes.joined()


async def test_rejected_replacement_stop_does_not_loop(env):
    entry, stop_id = await env.filled_stock_entry()
    env.broker.on_order_status(env.ex.on_order_status)
    await env.broker.emit_order_status(stop_id, "Inactive")
    ((_, new_id),) = env.broker.placed_stops
    await env.broker.emit_order_status(new_id, "Inactive")
    assert len(env.broker.placed_stops) == 1
    assert "re-arm rejected, manual action required" in env.notes.joined()


async def test_force_close_keeps_terms_of_approval_landing_during_quote(env):
    entry = env.add(state="filled", instrument=OPT, qty=2, limit_price=2.0, stop_price=None)
    await env.seed_fill(entry, 2)
    env.option_position(OPT, 2)
    await env.ex.expiry_sweep(date(2026, 12, 8))
    (prop,) = env.submitted
    real_quote = env.broker.quote

    async def quote_while_owner_approves(inst):
        assert env.store.transition(prop.id, {"pending"}, "approved", note="owner approved")
        return await real_quote(inst)

    env.broker.quote = quote_while_owner_approves  # type: ignore[method-assign]
    await env.ex.expiry_sweep(date(2026, 12, 14))
    stored = env.store.get_proposal(prop.id)
    assert stored.state == "approved"
    assert (stored.limit_price, stored.qty) == (prop.limit_price, prop.qty)
    assert env.broker.placed_exits == [] and env.events("auto_close_exception") == []


async def test_forced_close_expired_unfilled_is_forced_again(env):
    entry = env.add(state="filled", instrument=OPT, qty=2, limit_price=2.0, stop_price=None)
    await env.seed_fill(entry, 2)
    env.option_position(OPT, 2)
    await env.ex.expiry_sweep(date(2026, 12, 14))  # T-1: forced
    (first,) = env.broker.placed_exits
    (exit_o,) = await env.orders(first.order_ref, "exit")
    await env.ex.eod_cancel()  # 15:55: the DAY order is still live, nothing reconciled
    assert env.state(first) == "working"
    await env.broker.emit_order_status(exit_o.ib_order_id, "Cancelled")  # DAY expiry
    await env.ex.expiry_sweep(date(2026, 12, 15))  # T-0
    assert "did not fill" in env.notes.joined()
    assert len(env.broker.placed_exits) == 2
    assert env.state(first) == "working"
    assert len(env.events("auto_close_exception")) == 2


async def test_eod_reconciles_expired_exit(env):
    entry, _ = await env.filled_stock_entry()
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x.id)
    (exit_o,) = await env.orders(x.order_ref, "exit")
    await env.broker.emit_order_status(exit_o.ib_order_id, "Cancelled")
    await env.ex.eod_cancel()
    assert env.state(x) == "cancelled"
    assert env.last_note(x).startswith("day expired")


async def test_eod_reconcile_sees_exit_placed_during_entry_cancel(env):
    held, _ = await env.filled_stock_entry()
    p = env.add(qty=10, instrument=Instrument(kind="STK", symbol="MSFT", multiplier=1.0))
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    real_cancel = env.broker.cancel

    async def cancel_while_exit_goes_live(oid: int) -> None:
        if oid == entry.ib_order_id:  # the owner's approved exit executes meanwhile
            await env.ex.execute(x.id)
        await real_cancel(oid)

    env.broker.cancel = cancel_while_exit_goes_live  # type: ignore[method-assign]
    env.notes.texts.clear()
    await env.ex.eod_cancel()
    assert env.state(x) == "working"
    assert "did not fill" not in env.notes.joined()
    assert env.state(p) == "cancelled"


# --- Task 12: stop check on entry fills, backfill dedupe, halt cancel ----------------------

async def test_on_fill_rearms_missing_stop_of_entry(env):
    """Owner cancelled the bracket stop of an unfilled entry; then the entry fills."""
    env.broker.on_order_status(env.ex.on_order_status)
    p = env.add(qty=10)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    (stop,) = await env.orders(p.order_ref, "stop")
    await env.broker.emit_order_status(stop.ib_order_id, "Cancelled")  # nothing held yet
    assert env.broker.placed_stops == []
    await env.broker.emit_fill(entry.ib_order_id, qty=10, price=100.0)
    ((ref, new_id),) = env.broker.placed_stops
    assert ref == p.order_ref
    assert (env.broker.order(new_id).qty, env.broker.order(new_id).price) == (10, 95.0)
    assert "UNPROTECTED AAPL" in env.notes.joined() and "re-armed" in env.notes.joined()


async def test_on_fill_with_live_stop_does_not_rearm(env):
    p, _ = await env.filled_stock_entry()
    assert env.broker.placed_stops == []
    assert "UNPROTECTED" not in env.notes.joined()


async def test_on_fill_option_entry_needs_no_stop(env):
    p = env.add(instrument=OPT, qty=1, limit_price=2.0, stop_price=None)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    await env.broker.emit_fill(entry.ib_order_id, qty=1, price=2.0)
    assert env.broker.placed_stops == [] and "UNPROTECTED" not in env.notes.joined()


async def test_on_fill_skips_already_recorded_execution(env):
    p = env.add(qty=10)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    ev = await env.broker.emit_fill(entry.ib_order_id, qty=4, price=100.0)
    n = len(env.notes.texts)
    await env.ex.on_fill(ev)  # the same execution again (backfill after a restart)
    assert len(env.events("fill")) == 1
    assert len(env.notes.texts) == n


async def test_cancel_working_entries_keeps_stops_of_partial_fills(env):
    a = env.add(qty=10)
    await env.ex.execute(a.id)
    (a_entry,) = await env.orders(a.order_ref, "entry")
    (a_stop,) = await env.orders(a.order_ref, "stop")
    await env.broker.emit_fill(a_entry.ib_order_id, qty=4, price=100.0)
    # v1 allows one agent lot per instrument: the second entry is on another symbol.
    b = env.add(qty=5, instrument=Instrument(kind="STK", symbol="MSFT", multiplier=1.0))
    await env.ex.execute(b.id)
    n = await env.ex.cancel_working_entries(label="HALT")
    assert n == 2
    assert env.state(a) == "cancelled" and env.state(b) == "cancelled"
    assert env.broker.order(a_stop.ib_order_id).qty == 4  # stop resized, kept
    assert await env.orders(b.order_ref) == []
    assert "HALT" in env.notes.joined()


# --- Task 12 fix round 1: stop coverage (I2, I3), cancel lock (M4) ------------------------

async def test_on_fill_raises_rearmed_stop_when_more_fills(env):
    """Owner cancels the bracket stop; 4 fill (stop re-armed for 4); 6 more fill: the
    stop must grow to 10, not leave 6 shares naked."""
    env.broker.on_order_status(env.ex.on_order_status)
    p = env.add(qty=10)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    (stop,) = await env.orders(p.order_ref, "stop")
    await env.broker.emit_order_status(stop.ib_order_id, "Cancelled")
    await env.broker.emit_fill(entry.ib_order_id, qty=4, price=100.0)
    ((_, new_id),) = env.broker.placed_stops
    assert env.broker.order(new_id).qty == 4
    await env.broker.emit_fill(entry.ib_order_id, qty=6, price=100.0)
    assert env.broker.stop_qty_changes == [(new_id, 10)]
    assert env.broker.order(new_id).qty == 10
    assert len(env.broker.placed_stops) == 1
    assert "resized to 10" in env.notes.joined()


def _held_stock(env, p, filled: int, stop_qty: int, stop_id: int = 700) -> None:
    env.store.log_event("fill", {"id": p.id, "kind": "entry", "order": 600, "qty": filled,
                                 "cum_qty": filled, "price": 100.0, "ts": "x"})
    env.broker.add_position(Position(instrument=STK, qty=filled, avg_cost=100.0,
                                     market_value_usd=filled * 100.0,
                                     risk_usd=filled * 100.0))
    env.broker.add_open_order(OpenOrder(order_ref=p.order_ref, ib_order_id=stop_id,
                                        instrument=STK, side="SELL", qty=stop_qty, filled=0,
                                        kind="stop", price=95.0))


async def test_verify_stops_raises_short_stop(env):
    p = env.add(state="filled", qty=10)
    _held_stock(env, p, filled=10, stop_qty=4)
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [(700, 10)]
    assert env.broker.placed_stops == []
    assert "UNPROTECTED AAPL" in env.notes.joined()


async def test_verify_stops_shrinks_over_cover(env):
    """Entry of 10, 6 filled, its DAY order gone, the bracket stop still at 10."""
    p = env.add(state="filled", qty=10)
    _held_stock(env, p, filled=6, stop_qty=10)
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [(700, 6)]
    assert "OVER-PROTECTED AAPL" in env.notes.joined()


async def test_verify_stops_leaves_working_bracket_alone(env):
    """A partly filled entry still working: its full-size bracket stop is correct."""
    p = env.add(qty=10)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    await env.broker.emit_fill(entry.ib_order_id, qty=4, price=100.0)
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [] and env.broker.placed_stops == []


async def test_verify_stops_never_cancels_without_confirmed_holding(env):
    p = env.add(state="filled", qty=10)
    _held_stock(env, p, filled=10, stop_qty=10)
    env.broker._positions.clear()  # IB shows nothing held
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [] and env.broker.cancelled == []
    assert "check manually" in env.notes.joined()


async def test_halt_and_eod_cancel_do_not_overlap(env):
    import asyncio

    p = env.add(qty=10)
    await env.ex.execute(p.id)
    n1, n2 = await asyncio.gather(env.ex.cancel_working_entries("HALT"),
                                  env.ex.cancel_working_entries("EOD"))
    assert sorted([n1, n2]) == [0, 1]  # the second saw it already cancelled
    assert env.state(p) == "cancelled"


# --- Task 12 fix round 4: one agent lot per instrument, one stop invariant ---------------
#
# R = abs(agent-held, capped by IB) on the closing side; S = live agent stops there.
# Settled lot: S == R. Working lot: R <= S <= R + the entry's unfilled rest (its bracket
# child is sized for the whole entry). Ambiguous books are only reported.


def _stop_cover(orders, inst=STK) -> float:
    return sum(o.qty - o.filled for o in orders
               if o.kind == "stop" and o.instrument == inst and o.order_ref.startswith("pm-"))


async def _legacy_addon(env, settled_stop: int = 8, addon_fill: int = 0):
    """Settled 8 plus an add-on of 4 placed before v1's single-lot rule existed."""
    p = env.add(state="filled", qty=8)
    _held_stock(env, p, filled=8, stop_qty=settled_stop)
    q = env.add(state="working", qty=4)
    q_entry, q_stop = await env.broker.place_entry(q)
    if addon_fill:
        await env.broker.emit_fill(q_entry, qty=addon_fill, price=100.0)
    return p, q, q_entry, q_stop


async def test_c1_single_settled_lot_lost_stop_is_rearmed_in_full(env):
    p = env.add(state="filled", qty=10)
    _held_stock(env, p, filled=10, stop_qty=10)
    del env.broker._orders[700]  # lost while the agent was down: no status ever seen
    await env.ex.verify_stops()
    ((ref, new_id),) = env.broker.placed_stops
    assert ref == p.order_ref
    assert (env.broker.order(new_id).qty, env.broker.order(new_id).price) == (10, 95.0)
    assert env.broker.cancelled == []


async def test_c2_working_entry_without_stop_gets_its_filled_part_protected(env):
    q = env.add(qty=10)
    await env.ex.execute(q.id)
    (q_entry,) = await env.orders(q.order_ref, "entry")
    (q_stop,) = await env.orders(q.order_ref, "stop")
    await env.broker.emit_fill(q_entry.ib_order_id, qty=4, price=100.0)
    del env.broker._orders[q_stop.ib_order_id]  # bracket stop gone, no status seen
    await env.ex.verify_stops()
    ((ref, new_id),) = env.broker.placed_stops
    assert ref == q.order_ref and env.broker.order(new_id).qty == 4
    assert env.broker.cancelled == [] and env.ex._own_cancels == set()
    assert env.broker.order(q_entry.ib_order_id).kind == "entry"  # entry left working


async def test_i1_exit_cancels_working_entry_first_and_never_oversells(env):
    p = env.add(qty=10)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    (stop,) = await env.orders(p.order_ref, "stop")
    await env.broker.emit_fill(entry.ib_order_id, qty=6, price=100.0)
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x.id)
    assert entry.ib_order_id in env.broker.cancelled
    assert env.broker.stop_qty_changes == [(stop.ib_order_id, 6)]
    assert env.state(p) == "cancelled" and env.last_note(p) == "partial 6/10"
    (sent,) = env.broker.placed_exits
    assert sent.id == x.id and sent.qty == 6
    assert env.store.get_proposal(x.id).qty == 6
    assert env.state(x) == "working"
    orders = await env.broker.open_orders()
    assert [o for o in orders if o.kind == "entry"] == []
    assert _stop_cover(orders) == env.ex.agent_held(STK) == 6
    (exit_o,) = await env.orders(x.order_ref, "exit")
    await env.broker.emit_fill(exit_o.ib_order_id, qty=6, price=101.0)
    assert env.state(x) == "filled" and env.ex.agent_held(STK) == 0
    assert _stop_cover(await env.broker.open_orders()) == 0


async def test_exit_fails_closed_when_working_entry_cancel_not_confirmed(env):
    p = env.add(qty=10)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    await env.broker.emit_fill(entry.ib_order_id, qty=6, price=100.0)

    async def cancel_never_lands(oid: int) -> None:
        env.broker.cancelled.append(oid)

    env.broker.cancel = cancel_never_lands  # type: ignore[method-assign]
    x = env.add(kind="exit", side="SELL", qty=6, stop_price=None)
    await env.ex.execute(x.id)
    assert env.state(x) == "failed" and env.broker.placed_exits == []
    assert "working entry" in env.last_note(x)


async def test_addon_entry_refused_in_v1(env):
    held, _ = await env.filled_stock_entry()
    q = env.add(qty=5)
    await env.ex.execute(q.id)
    assert env.state(q) == "failed" and env.last_note(q) == "add-on not supported in v1"
    assert [p.id for p in env.broker.placed_entries] == [held.id]
    assert "add-on not supported in v1" in env.notes.joined()


async def test_second_entry_beside_working_or_approved_entry_refused(env):
    first = env.add(qty=10)
    await env.ex.execute(first.id)  # working, nothing filled: agent holds 0
    second = env.add(qty=3)
    await env.ex.execute(second.id)
    assert env.state(second) == "failed"
    assert env.last_note(second) == "add-on not supported in v1"
    msft = Instrument(kind="STK", symbol="MSFT", multiplier=1.0)
    env.add(qty=1, instrument=msft)  # approved, not yet executed
    third = env.add(qty=1, instrument=msft)
    await env.ex.execute(third.id)
    assert env.state(third) == "failed"
    assert len(env.broker.placed_entries) == 1


async def test_short_working_child_raised_up_to_r(env):
    q = env.add(qty=10)
    await env.ex.execute(q.id)
    (q_entry,) = await env.orders(q.order_ref, "entry")
    (q_stop,) = await env.orders(q.order_ref, "stop")
    await env.broker.emit_fill(q_entry.ib_order_id, qty=6, price=100.0)
    env.broker._orders[q_stop.ib_order_id] = replace(q_stop, qty=2.0)  # shrunk outside
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [(q_stop.ib_order_id, 6)]
    assert env.broker.placed_stops == []
    assert "UNPROTECTED AAPL" in env.notes.joined()


async def test_working_child_never_raised_above_entry_qty_gap_gets_own_stop(env):
    """Records hold 12 for a working entry of 10 (a duplicated execution, say): the
    bracket child stops at 10 and the other 2 get a separate stop."""
    q = env.add(state="working", qty=10)
    q_entry, q_stop = await env.broker.place_entry(q)
    env.broker._orders[q_entry] = replace(env.broker.order(q_entry), filled=6.0)
    env.broker._orders[q_stop] = replace(env.broker.order(q_stop), qty=8.0)
    for order, cum in ((600, 10), (601, 2)):
        env.store.log_event("fill", {"id": q.id, "kind": "entry", "order": order, "qty": cum,
                                     "cum_qty": cum, "price": 100.0, "ts": "x"})
    env.broker.add_position(Position(instrument=STK, qty=12, avg_cost=100.0,
                                     market_value_usd=1200.0, risk_usd=1200.0))
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [(q_stop, 10)]
    ((ref, gap_id),) = env.broker.placed_stops
    assert ref == q.order_ref and env.broker.order(gap_id).qty == 2
    assert env.broker.raw_ref(gap_id) == f"{q.order_ref}:stop2"
    assert _stop_cover(await env.broker.open_orders()) == 12


async def test_over_stop_shrunk_to_r_largest_first(env):
    p = env.add(state="filled", qty=10)
    _held_stock(env, p, filled=6, stop_qty=10)
    env.broker.add_open_order(OpenOrder(order_ref=p.order_ref, ib_order_id=701, instrument=STK,
                                        side="SELL", qty=3, filled=0, kind="stop", price=95.0))
    await env.ex.verify_stops()
    assert env.broker.cancelled == []  # R > 0: nothing cancelled
    assert _stop_cover(await env.broker.open_orders()) == 6
    assert env.broker.stop_qty_changes[0][0] == 700  # the largest first
    assert "OVER-PROTECTED AAPL" in env.notes.joined()


async def test_over_stop_cancelled_only_when_agent_holds_nothing(env):
    """The agent exited; the owner holds 10 of their own. The leftover stop would sell
    the owner's shares: cancelled (R is 0 and the records say nothing is held)."""
    p = env.add(state="filled", qty=10)
    _held_stock(env, p, filled=10, stop_qty=10)
    x = env.add(state="filled", kind="exit", side="SELL", qty=10, stop_price=None)
    env.store.log_event("fill", {"id": x.id, "kind": "exit", "order": 601, "qty": 10,
                                 "cum_qty": 10, "price": 101.0, "ts": "x"})
    await env.ex.verify_stops()
    assert env.broker.cancelled == [700]
    assert 700 in env.ex._own_cancels
    log = env.events("stop_resized")[-1]
    assert (log["from"], log["to"], log.get("cancelled")) == (10, 0, True)


async def test_failed_cancel_is_not_left_in_own_cancels(env):
    p = env.add(state="filled", qty=10)
    _held_stock(env, p, filled=10, stop_qty=10)
    x = env.add(state="filled", kind="exit", side="SELL", qty=10, stop_price=None)
    env.store.log_event("fill", {"id": x.id, "kind": "exit", "order": 601, "qty": 10,
                                 "cum_qty": 10, "price": 101.0, "ts": "x"})

    async def cancel_fails(oid: int) -> None:
        raise RuntimeError("not connected")

    env.broker.cancel = cancel_fails  # type: ignore[method-assign]
    await env.ex.verify_stops()
    assert 700 not in env.ex._own_cancels
    assert "could not shrink stop 700" in env.notes.joined()


async def test_legacy_multi_lot_is_reported_not_resized(env):
    """C2's original shape: a leftover settled stop beside a working add-on."""
    await _legacy_addon(env, settled_stop=4, addon_fill=2)
    env.notes.texts.clear()
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [] and env.broker.placed_stops == []
    assert env.broker.cancelled == []
    assert "UNPROTECTED/OVER-COVERED AAPL — check manually" in env.notes.joined()


async def test_stops_on_the_opposite_side_are_reported_not_resized(env):
    p = env.add(state="filled", qty=10)
    _held_stock(env, p, filled=10, stop_qty=10)
    env.broker.add_open_order(OpenOrder(order_ref=p.order_ref, ib_order_id=702, instrument=STK,
                                        side="BUY", qty=2, filled=0, kind="stop", price=105.0))
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [] and env.broker.cancelled == []
    assert "UNPROTECTED/OVER-COVERED AAPL — check manually" in env.notes.joined()


async def test_place_stop_room_agrees_with_executor(env):
    """The round-3 mismatch: held 8, its settled stop lost, an unfilled add-on bracket of
    4. Never a ValueError followed by silence: legacy book, reported."""
    _p, _q, _, _ = await _legacy_addon(env)
    del env.broker._orders[700]
    env.notes.texts.clear()
    await env.ex.verify_stops()
    assert env.broker.placed_stops == []
    assert "UNPROTECTED/OVER-COVERED AAPL — check manually" in env.notes.joined()
    # Single lot beside 5 manual shares: the executor's gap is exactly the broker's room.
    env2 = Env()
    q = env2.add(qty=10)
    await env2.ex.execute(q.id)
    (e2,) = await env2.orders(q.order_ref, "entry")
    (s2,) = await env2.orders(q.order_ref, "stop")
    env2.broker.add_position(Position(instrument=STK, qty=5, avg_cost=90.0,
                                      market_value_usd=450.0, risk_usd=450.0))
    await env2.broker.emit_fill(e2.ib_order_id, qty=4, price=100.0)  # held 9: 4 agent
    del env2.broker._orders[s2.ib_order_id]
    await env2.ex.verify_stops()
    ((_, new_id),) = env2.broker.placed_stops
    assert env2.broker.order(new_id).qty == 4
    with pytest.raises(ValueError):  # one more would cover the owner's shares
        await env2.broker.place_stop(q.order_ref, STK, 1, 95.0, agent_qty=4, role="stop2")
    assert "re-arm failed" not in env2.notes.joined()


async def test_single_lot_cover_invariant_grid():
    """Small grid of single-lot books: after verify_stops the agent stop cover equals
    the agent holding (a working lot: between it and it plus the entry's unfilled rest),
    or the owner was asked to check manually."""
    bad = []
    for qty in (4, 10):
        for filled in sorted({0, 1, qty // 2, qty}):
            for working in (False, True):
                if working and filled == qty:
                    continue
                for exited in sorted({0, filled // 2, filled}):
                    for stop in sorted({0, 1, filled, qty, qty + 2}):
                        e = Env()
                        p = e.add(state="working" if working else "filled", qty=qty)
                        if filled:
                            e.store.log_event("fill", {"id": p.id, "kind": "entry",
                                                       "order": 600, "qty": filled,
                                                       "cum_qty": filled, "price": 100.0,
                                                       "ts": "x"})
                        if exited:
                            x = e.add(state="filled", kind="exit", side="SELL", qty=exited,
                                      stop_price=None)
                            e.store.log_event("fill", {"id": x.id, "kind": "exit",
                                                       "order": 601, "qty": exited,
                                                       "cum_qty": exited, "price": 101.0,
                                                       "ts": "x"})
                        held = filled - exited
                        if held:
                            e.broker.add_position(Position(
                                instrument=STK, qty=held, avg_cost=100.0,
                                market_value_usd=held * 100.0, risk_usd=held * 100.0))
                        if working:
                            e.broker.add_open_order(OpenOrder(
                                order_ref=p.order_ref, ib_order_id=500, instrument=STK,
                                side="BUY", qty=qty, filled=filled, kind="entry",
                                price=100.0))
                        if stop:
                            e.broker.add_open_order(OpenOrder(
                                order_ref=p.order_ref, ib_order_id=700, instrument=STK,
                                side="SELL", qty=stop, filled=0, kind="stop", price=95.0))
                        await e.ex.verify_stops()
                        cover = _stop_cover(await e.broker.open_orders())
                        hi = held + (qty - filled if working else 0)
                        ok = held <= cover <= hi
                        if not ok and "check manually" not in e.notes.joined():
                            bad.append((qty, filled, working, exited, stop, cover))
                        if cover > hi and "check manually" not in e.notes.joined():
                            bad.append(("over", qty, filled, working, exited, stop, cover))
    assert bad == []


async def test_verify_stops_side_follows_sign_for_short_future(env):
    fut = Instrument(kind="FUT", symbol="MES", multiplier=5.0, expiry=date(2027, 3, 19),
                     exchange="CME")
    short = env.add(state="filled", instrument=fut, side="SELL", qty=2, limit_price=5000.0,
                    stop_price=5050.0)
    env.store.log_event("fill", {"id": short.id, "kind": "entry", "order": 610, "qty": 2,
                                 "cum_qty": 2, "price": 5000.0, "ts": "x"})
    env.add(state="cancelled", instrument=fut, side="BUY", qty=1, limit_price=4990.0,
            stop_price=4950.0)  # a later long entry that never filled
    env.broker.add_position(Position(instrument=fut, qty=-2, avg_cost=5000.0,
                                     market_value_usd=-50_000.0, risk_usd=500.0))
    # Over-covering buy stop: only a side taken from the (short) sign sees it to trim.
    env.broker.add_open_order(OpenOrder(order_ref=short.order_ref, ib_order_id=711,
                                        instrument=fut, side="BUY", qty=3, filled=0,
                                        kind="stop", price=5050.0))
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [(711, 2)]
    assert env.broker.placed_stops == []
    assert "UNPROTECTED" not in env.notes.joined()


# --- Task 12 fix round 5: the add-on gate reads the agent's own records too ---------------

async def test_addon_refused_when_records_hold_but_ib_shows_none(env):
    """The owner sold the agent's shares by hand: records 10, IB 0. Still one lot."""
    p = env.add(state="filled", qty=10)
    env.store.log_event("fill", {"id": p.id, "kind": "entry", "order": 600, "qty": 10,
                                 "cum_qty": 10, "price": 100.0, "ts": "x"})
    q = env.add(qty=5)
    await env.ex.execute(q.id)
    assert env.state(q) == "failed" and env.last_note(q) == "add-on not supported in v1"
    assert env.broker.placed_entries == []


async def test_addon_refused_while_portfolio_lags_a_full_fill(env):
    p = env.add(qty=10)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    await env.broker.emit_fill(entry.ib_order_id, qty=10, price=100.0,
                               update_positions=False)  # IB portfolio not updated yet
    assert env.ex.agent_qty(STK, await env.broker.positions()) == 0
    q = env.add(qty=5)
    await env.ex.execute(q.id)
    assert env.state(q) == "failed" and env.last_note(q) == "add-on not supported in v1"
    assert [x.id for x in env.broker.placed_entries] == [p.id]


# --- final review fixes: IB rejections (I1) and one exit at a time (I3) ---------------------

async def _working_entry(env, qty: int = 10) -> tuple[Proposal, int, int]:
    """A working bracket entry with status callbacks wired: (proposal, entry id, stop id)."""
    env.broker.on_order_status(env.ex.on_order_status)
    p = env.add(qty=qty)
    await env.ex.execute(p.id)
    (entry,) = await env.orders(p.order_ref, "entry")
    (stop,) = await env.orders(p.order_ref, "stop")
    return p, entry.ib_order_id, stop.ib_order_id


async def test_ib_rejected_entry_fails_and_notifies(env):
    p, entry_id, stop_id = await _working_entry(env)
    env.notes.texts.clear()
    await env.broker.emit_order_status(entry_id, "Inactive",
                                       reason="Error 201: Order rejected - margin")
    assert env.state(p) == "failed"
    assert "Inactive" in env.last_note(p) and "margin" in env.last_note(p)
    text = env.notes.joined()
    assert "REJECTED" in text and "AAPL" in text and "margin" in text
    # The orphan bracket child of an unfilled entry is cancelled, without an alarm.
    assert stop_id in env.broker.cancelled
    assert await env.orders(p.order_ref) == []
    assert "UNPROTECTED" not in text and env.broker.placed_stops == []


async def test_rejection_reported_as_cancelled_with_error_code_is_a_failure(env):
    """ib_async turns an order error into status Cancelled with the error in the log."""
    p, entry_id, _ = await _working_entry(env)
    await env.broker.emit_order_status(entry_id, "Cancelled", reason="Error 201: rejected",
                                       error_code=201)
    assert env.state(p) == "failed"


async def test_owner_cancel_of_entry_marks_cancelled(env):
    p, entry_id, _ = await _working_entry(env)
    env.notes.texts.clear()
    await env.broker.emit_order_status(entry_id, "Cancelled")
    assert env.state(p) == "cancelled"
    assert "CANCELLED" in env.notes.joined() and "AAPL" in env.notes.joined()


async def test_entry_cancelled_after_partial_fill_keeps_fills_and_sizes_stop(env):
    p, entry_id, stop_id = await _working_entry(env)
    await env.broker.emit_fill(entry_id, qty=6, price=100.0)
    env.notes.texts.clear()
    await env.broker.emit_order_status(entry_id, "Cancelled")
    assert env.state(p) == "cancelled" and "6/10" in env.last_note(p)
    assert env.ex.agent_held(STK) == 6
    assert env.broker.order(stop_id).qty == 6  # the stop invariant: S == R
    assert "6/10" in env.notes.joined()


async def test_own_eod_cancel_status_is_not_reported_twice(env):
    p, entry_id, _ = await _working_entry(env)
    await env.ex.eod_cancel()
    assert env.state(p) == "cancelled" and env.last_note(p) == "eod unfilled"
    n = len(env.notes.texts)
    await env.ex.on_order_status(OrderUpdate(order_ref=p.order_ref, ib_order_id=entry_id,
                                             status="Cancelled", filled=0, remaining=10,
                                             avg_fill_price=0, kind="entry"))
    assert env.state(p) == "cancelled" and env.last_note(p) == "eod unfilled"
    assert len(env.notes.texts) == n


async def test_ib_rejected_exit_fails_and_says_position_still_open(env):
    entry, _ = await env.filled_stock_entry()
    env.broker.on_order_status(env.ex.on_order_status)
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x.id)
    (exit_o,) = await env.orders(x.order_ref, "exit")
    env.notes.texts.clear()
    await env.broker.emit_order_status(exit_o.ib_order_id, "Inactive",
                                       reason="Error 110: price does not conform")
    assert env.state(x) == "failed"
    text = env.notes.joined()
    assert "REJECTED" in text and "still holds 10" in text and "price does not conform" in text
    # The OCA replacement stop is untouched and still covers the holding.
    assert _stop_cover(await env.broker.open_orders()) == 10
    assert env.broker.placed_stops == []


async def test_eod_fails_working_entry_with_no_live_order(env):
    p, entry_id, stop_id = await _working_entry(env)
    # IB dropped the entry without a status reaching us (e.g. during an outage).
    env.broker._orders.pop(entry_id)
    env.notes.texts.clear()
    await env.ex.eod_cancel()
    assert env.state(p) == "failed" and "no live order" in env.last_note(p)
    assert "AAPL" in env.notes.joined() and "no live order" in env.notes.joined()


async def test_eod_partial_working_entry_with_no_live_order_is_cancelled(env):
    p, entry_id, stop_id = await _working_entry(env)
    await env.broker.emit_fill(entry_id, qty=4, price=100.0)
    env.broker._orders.pop(entry_id)
    await env.ex.eod_cancel()
    assert env.state(p) == "cancelled" and "4/10" in env.last_note(p)
    assert env.broker.order(stop_id).qty == 4


async def test_second_exit_refused_while_an_exit_order_is_live(env):
    entry, _ = await env.filled_stock_entry()
    x1 = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x1.id)
    x2 = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x2.id)
    assert env.state(x2) == "failed" and "exit already in flight" in env.last_note(x2)
    assert "exit already in flight" in env.notes.joined()
    assert [q.id for q in env.broker.placed_exits] == [x1.id]
    assert env.state(x1) == "working"


@pytest.mark.parametrize("other_state", ["approved", "executing", "working"])
async def test_exit_refused_while_another_exit_proposal_is_in_flight(env, other_state):
    entry, _ = await env.filled_stock_entry()
    env.add(state=other_state, kind="trim", side="SELL", qty=5, stop_price=None,
            created_at=NOW - timedelta(minutes=1))  # older: it goes first
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x.id)
    assert env.state(x) == "failed" and "exit already in flight" in env.last_note(x)
    assert env.broker.placed_exits == []


async def test_two_exits_sent_at_once_exactly_one_goes(env):
    entry, _ = await env.filled_stock_entry()
    x1 = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    x2 = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await asyncio.gather(env.ex.execute(x1.id), env.ex.execute(x2.id))
    assert len(env.broker.placed_exits) == 1
    assert sorted([env.state(x1), env.state(x2)]) == ["failed", "working"]


async def test_force_close_refused_beside_a_live_review_exit_but_own_retry_adopts(env):
    entry = env.add(state="filled", instrument=OPT, qty=2, limit_price=2.0, stop_price=None)
    await env.seed_fill(entry, 2)
    env.option_position(OPT, 2)
    review_exit = env.add(kind="exit", instrument=OPT, side="SELL", qty=2, stop_price=None,
                          limit_price=2.0)
    await env.ex.execute(review_exit.id)
    await env.ex.expiry_sweep(date(2026, 12, 14))  # T-1: force, but an exit is live
    assert env.state_of(expiry_close_id(OPT)) == "failed"
    assert [q.id for q in env.broker.placed_exits] == [review_exit.id]
    # Its own earlier attempt still live (same id) is adopted, never refused or re-sent.
    await env.broker.emit_order_status(
        (await env.orders(review_exit.order_ref, "exit"))[0].ib_order_id, "Cancelled")
    await env.ex.expiry_sweep(date(2026, 12, 14))
    assert len(env.broker.placed_exits) == 2
    close = env.broker.placed_exits[-1]
    env.store.transition(close.id, {"working"}, "failed", note="test: lost track")
    await env.ex.expiry_sweep(date(2026, 12, 14))
    assert len(env.broker.placed_exits) == 2
    assert env.state_of(close.id) == "working"
    assert env.events("order_adopted")[-1]["id"] == close.id


async def test_fake_exit_without_stop_refuses_more_than_held():
    fb = FakeBroker()
    fb.add_position(Position(instrument=OPT, qty=2, avg_cost=2.0, market_value_usd=400.0,
                             risk_usd=400.0))
    over = Proposal(created_at=NOW, kind="exit", instrument=OPT, side="SELL", qty=3,
                    limit_price=2.0, stop_price=None, max_loss_usd=0.0, exposure_usd=0.0,
                    memo=None, verdict=None, regime="risk_on")
    with pytest.raises(ExitAborted):
        await fb.place_exit(over)
    with pytest.raises(ExitAborted):
        await fb.place_exit(over.model_copy(update={"side": "BUY", "qty": 1}))
    assert fb.placed_exits == []
    (oid,) = await fb.place_exit(over.model_copy(update={"qty": 2}))
    assert fb.order(oid).qty == 2


def test_session_count_works_years_ahead():
    """Final review M1: the executor's expiry session count reuses the bounded helper."""
    from pm_agent.execution.executor import _sessions_left

    assert _sessions_left(date(2031, 6, 2), date(2031, 6, 9)) == 5


async def test_exit_cancelled_by_its_oca_stop_filling_says_nothing_left(env):
    entry, _ = await env.filled_stock_entry()
    env.broker.on_order_status(env.ex.on_order_status)
    x = env.add(kind="exit", side="SELL", qty=10, stop_price=None)
    await env.ex.execute(x.id)
    (exit_o,) = await env.orders(x.order_ref, "exit")
    (oca_stop,) = await env.orders(entry.order_ref, "stop")
    await env.broker.emit_fill(oca_stop.ib_order_id, qty=10, price=94.0)  # stopped out
    env.broker.add_open_order(exit_o)  # IB lists the exit until its cancel is reported
    env.notes.texts.clear()
    await env.broker.emit_order_status(exit_o.ib_order_id, "Cancelled")
    assert env.state(x) == "cancelled"
    assert "nothing left to sell" in env.notes.joined()


async def test_entry_status_settle_failure_still_tells_the_owner(env):
    p, entry_id, _ = await _working_entry(env)
    await env.broker.emit_fill(entry_id, qty=6, price=100.0)

    async def broken():
        raise ConnectionError("gateway")

    real = env.broker.open_orders
    env.notes.texts.clear()
    env.broker.open_orders = broken  # type: ignore[method-assign]
    try:
        await env.broker.emit_order_status(entry_id, "Cancelled")
    finally:
        env.broker.open_orders = real  # type: ignore[method-assign]
    assert env.state(p) == "cancelled"
    text = env.notes.joined()
    assert "CANCELLED at IB" in text and "6/10" in text and "FAILED" in text
