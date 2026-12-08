from datetime import UTC, date, datetime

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


async def test_trim_aborts_and_keeps_stop(env):
    entry, stop_id = await env.filled_stock_entry()
    t = env.add(kind="trim", side="SELL", qty=4, stop_price=None)
    await env.ex.execute(t.id)
    assert env.state(t) == "failed"
    assert "trims disabled" in env.last_note(t)
    assert env.broker.placed_stops == []
    assert env.broker.order(stop_id).qty == 10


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
    b = env.add(qty=5)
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


# --- Task 12 fix round 2: add-on entries working next to a settled holding ----------------

async def _settled_plus_addon(env, settled_stop: int = 8):
    p = env.add(state="filled", qty=8)
    _held_stock(env, p, filled=8, stop_qty=settled_stop)
    q = env.add(qty=4)  # an add-on, approved and sent: bracket stop of 4
    await env.ex.execute(q.id)
    (q_entry,) = await env.orders(q.order_ref, "entry")
    (q_stop,) = await env.orders(q.order_ref, "stop")
    return p, q, q_entry, q_stop


async def test_verify_stops_keeps_settled_stop_beside_unfilled_addon(env):
    _, _, _, q_stop = await _settled_plus_addon(env)
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [] and env.broker.placed_stops == []
    assert env.broker.order(700).qty == 8 and env.broker.order(q_stop.ib_order_id).qty == 4
    assert "OVER-PROTECTED" not in env.notes.joined()


async def test_verify_stops_keeps_stops_beside_partly_filled_addon(env):
    _, _, q_entry, q_stop = await _settled_plus_addon(env)
    await env.broker.emit_fill(q_entry.ib_order_id, qty=2, price=100.0)  # held 10
    env.notes.texts.clear()
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [] and env.broker.placed_stops == []
    assert env.broker.order(700).qty == 8 and env.broker.order(q_stop.ib_order_id).qty == 4
    assert "no agent holding" not in env.notes.joined()
    assert "OVER-PROTECTED" not in env.notes.joined()


async def test_verify_stops_tops_up_short_settled_stop_beside_addon(env):
    """The add-on's unfilled bracket must not hide 4 unprotected settled shares."""
    await _settled_plus_addon(env, settled_stop=4)
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [(700, 8)]
    assert "UNPROTECTED AAPL" in env.notes.joined()


# --- Task 12 fix round 3: net cover of working entries ------------------------------------

async def test_addon_whose_bracket_fired_does_not_shrink_settled_stop(env):
    """Settled 8 with stop 8; add-on of 10: 6 filled, then its bracket stop sold those 6
    while the parent still works. The agent holds 8: the settled stop must stay at 8."""
    _settled = env.add(state="filled", qty=8)
    _held_stock(env, _settled, filled=8, stop_qty=8)
    q = env.add(qty=10)
    await env.ex.execute(q.id)
    (q_entry,) = await env.orders(q.order_ref, "entry")
    (q_stop,) = await env.orders(q.order_ref, "stop")
    await env.broker.emit_fill(q_entry.ib_order_id, qty=6, price=100.0)
    await env.broker.emit_fill(q_stop.ib_order_id, qty=6, price=95.0)
    assert env.ex.agent_held(STK) == 8
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [] and env.broker.cancelled == []
    assert env.broker.order(700).qty == 8
    assert "UNPROTECTED" not in env.notes.joined()


async def test_verify_stops_never_raises_a_working_bracket_child(env):
    q = env.add(qty=10)
    await env.ex.execute(q.id)
    (q_entry,) = await env.orders(q.order_ref, "entry")
    (q_stop,) = await env.orders(q.order_ref, "stop")
    await env.broker.emit_fill(q_entry.ib_order_id, qty=6, price=100.0)
    from dataclasses import replace
    env.broker._orders[q_stop.ib_order_id] = replace(q_stop, qty=2.0)  # shrunk outside
    await env.ex.verify_stops()
    assert env.broker.stop_qty_changes == [] and env.broker.placed_stops == []
    assert "check manually" in env.notes.joined()


async def test_leftover_settled_stop_beside_addon_is_cancelled_not_misreported(env):
    """The settled position was exited (its stop left over); the agent's 4 are all the
    working add-on's, under its own bracket."""
    p = env.add(state="filled", qty=5)
    _held_stock(env, p, filled=5, stop_qty=5)
    x = env.add(state="filled", kind="exit", side="SELL", qty=5, stop_price=None)
    env.store.log_event("fill", {"id": x.id, "kind": "exit", "order": 601, "qty": 5,
                                 "cum_qty": 5, "price": 101.0, "ts": "x"})
    env.broker._positions.clear()
    q = env.add(qty=10)
    await env.ex.execute(q.id)
    (q_entry,) = await env.orders(q.order_ref, "entry")
    await env.broker.emit_fill(q_entry.ib_order_id, qty=4, price=100.0)
    assert env.ex.agent_held(STK) == 4
    await env.ex.verify_stops()
    assert 700 in env.broker.cancelled
    assert "no agent holding" not in env.notes.joined()
    assert "OVER-PROTECTED AAPL" in env.notes.joined()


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
