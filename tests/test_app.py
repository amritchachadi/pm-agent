"""App wiring, reconciliation, commands and the job loop (Task 12).

Fakes only: FakeBroker, a recording notifier, a fake clock whose ``sleep`` advances time.
Never connects to IBKR or Telegram, never reads ``.env``.
"""

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from pm_agent.app import App
from pm_agent.broker.base import OpenOrder
from pm_agent.models import Instrument, Position, Proposal
from tests.fakes import FakeBroker

NY = ZoneInfo("America/New_York")
CFG = Path(__file__).resolve().parents[1] / "config"
STK = Instrument(kind="STK", symbol="AAPL")
MSFT = Instrument(kind="STK", symbol="MSFT")


def ny(y, m, d, hh, mm, ss=0) -> datetime:
    return datetime(y, m, d, hh, mm, ss, tzinfo=NY)


class FakeClock:
    """``now()`` and an async ``sleep`` that advances time. Hooks fire once their time has
    come; ``until`` stops the app."""

    def __init__(self, t: datetime) -> None:
        self.t = t
        self.hooks: list[tuple[datetime, object]] = []
        self.until: datetime | None = None
        self.app: App | None = None
        self.sleeps: list[float] = []

    def __call__(self) -> datetime:
        return self.t

    def at(self, t: datetime, fn) -> None:
        self.hooks.append((t, fn))

    async def sleep(self, s: float) -> None:
        assert s > 0, "the loop must never busy-wait"
        self.sleeps.append(s)
        self.t += timedelta(seconds=s)
        for hook in [h for h in self.hooks if h[0] <= self.t]:
            self.hooks.remove(hook)
            await hook[1]()
        if self.until is not None and self.t >= self.until and self.app is not None:
            self.app.stop()


class FakeNotifier:
    def __init__(self, secrets, commands, portfolio_fn) -> None:
        self.commands = commands
        self.portfolio_fn = portfolio_fn
        self.approvals = None
        self.texts: list[str] = []
        self.proposals: list[Proposal] = []
        self.events: list[str] = []

    def attach(self, approvals) -> None:
        self.approvals = approvals

    async def start(self) -> None:
        self.events.append("start")

    async def stop(self) -> None:
        self.events.append("stop")

    async def send(self, text: str) -> None:
        self.texts.append(text)

    async def send_proposal(self, p: Proposal) -> None:
        self.proposals.append(p)

    def joined(self) -> str:
        return "\n".join(self.texts)


class FlakyBroker(FakeBroker):
    """Counts connects; the next ``fail_connects`` attempts raise ConnectionError."""

    def __init__(self, **kw) -> None:
        super().__init__(**kw)
        self.connects = 0
        self.fail_connects = 0

    async def connect(self) -> str:
        self.connects += 1
        if self.fail_connects > 0:
            self.fail_connects -= 1
            raise ConnectionError("gateway down")
        return await super().connect()


class NoLLM:
    async def parse(self, **kw):
        return None


def make_app(tmp_path, clock: FakeClock, broker: FakeBroker | None = None) -> App:
    broker = broker or FlakyBroker()
    holder: dict = {}

    def notifier_factory(secrets, commands, portfolio_fn):
        holder["n"] = FakeNotifier(secrets, commands, portfolio_fn)
        return holder["n"]

    app = App(
        CFG,
        db_path=tmp_path / "pm.sqlite",
        log_dir=tmp_path / "logs",
        secrets=lambda: SimpleNamespace(telegram_chat_id=42, telegram_bot_token=None),
        broker_factory=lambda settings: broker,
        notifier_factory=notifier_factory,
        llm_factory=lambda store, settings: NoLLM(),
        clock=clock,
        sleep=clock.sleep,
    )
    app.build()
    clock.app = app
    app.fake_broker = broker  # type: ignore[attr-defined]
    app.fake_notes = holder["n"]  # type: ignore[attr-defined]
    return app


def record_jobs(app: App, log: list) -> None:
    for name in list(app.jobs):
        async def job(name=name):
            log.append((name, app.clock()))
        app.jobs[name] = job


def entry(**kw) -> Proposal:
    d = dict(created_at=datetime(2026, 12, 8, 14, 0, tzinfo=UTC), kind="entry",
             instrument=STK, side="BUY", qty=10, limit_price=100.0, stop_price=95.0,
             max_loss_usd=50.0, exposure_usd=1000.0, memo=None, verdict=None,
             regime="risk_on")
    d.update(kw)
    return Proposal(**d)


def state(app: App, p: Proposal) -> str:
    return app.store.get_proposal(p.id).state


# --- brief tests ------------------------------------------------------------------------

async def test_reconnect_reconciles_before_next_action(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 12, 20))
    app = make_app(tmp_path, clock)
    fb: FlakyBroker = app.fake_broker
    p = entry(state="approved")
    order: list = []
    record_jobs(app, order)
    real_reconcile = app.reconcile

    async def reconcile():
        order.append(("reconcile", app.clock()))
        await real_reconcile()

    app.reconcile = reconcile  # type: ignore[method-assign]

    async def outage():
        fb.fail_connects = 12  # ~7 min of backoff: the 12:30 review falls inside it
        await fb.emit_disconnect()

    async def fill_while_down():
        (o,) = [o for o in await fb.open_orders() if o.kind == "entry"]
        await fb.emit_fill(o.ib_order_id, qty=10, price=100.0, deliver=False)

    seen_held: list[int] = []

    async def review():
        order.append(("review", app.clock()))
        seen_held.append(app.executor.agent_held(STK))

    app.jobs["review"] = review
    async def approve_and_execute():  # owner approves at 12:21; the entry starts working
        app.store.save_proposal(p)
        await app.executor.execute(p.id)

    clock.at(ny(2026, 12, 8, 12, 21), approve_and_execute)
    clock.at(ny(2026, 12, 8, 12, 25), outage)
    clock.at(ny(2026, 12, 8, 12, 26), fill_while_down)
    clock.until = ny(2026, 12, 8, 12, 45)
    await app.run()

    names = [n for n, _ in order]
    assert names == ["reconcile", "reconcile", "review"]
    reconnect_t, review_t = order[1][1], order[2][1]
    assert reconnect_t > ny(2026, 12, 8, 12, 30)  # the review was due during the outage
    assert review_t >= reconnect_t
    assert seen_held == [10]  # the fill made while down was backfilled first
    assert state(app, p) == "filled"
    assert len(fb.placed_entries) == 1  # nothing re-sent
    notes = app.fake_notes.joined()
    assert "disconnected" in notes.lower() and "reconnected" in notes.lower()
    sleeps_while_down = [s for s in clock.sleeps if s > 1]
    assert max(sleeps_while_down) <= 60  # backoff capped


async def test_halt_cancels_entries_keeps_stops(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    app = make_app(tmp_path, clock)
    fb = app.fake_broker
    await app.start()
    app.executor.cancel_timeout_s = 0.2
    # A working entry partly filled, a working unfilled entry, a filled position with its
    # stop, and a working exit on another name.
    a = entry(state="approved")
    b = entry(state="approved", instrument=MSFT, qty=5)
    c = entry(state="approved", instrument=Instrument(kind="STK", symbol="NVDA"), qty=3)
    for p in (a, b, c):
        app.store.save_proposal(p)
        await app.executor.execute(p.id)
    orders = {o.order_ref + o.kind: o for o in await fb.open_orders()}
    await fb.emit_fill(orders[a.order_ref + "entry"].ib_order_id, qty=4, price=100.0)
    await fb.emit_fill(orders[c.order_ref + "entry"].ib_order_id, qty=3, price=100.0)
    x = entry(state="approved", kind="exit", instrument=c.instrument, side="SELL", qty=1,
              stop_price=None)
    app.store.save_proposal(x)
    await app.executor.execute(x.id)
    assert state(app, x) == "working"

    reply = await app.fake_notes.commands["halt"]()

    assert app.store.get_flag("halt") == "owner"
    assert "HALT" in reply.upper()
    assert state(app, a) == "cancelled" and state(app, b) == "cancelled"
    left = await fb.open_orders()
    assert not [o for o in left if o.kind == "entry"]
    a_stop = [o for o in left if o.order_ref == a.order_ref and o.kind == "stop"]
    assert [o.qty for o in a_stop] == [4]  # partial fill keeps a stop sized to the fill
    assert [o for o in left if o.order_ref == c.order_ref and o.kind == "stop"]  # OCA stop
    assert [o for o in left if o.order_ref == x.order_ref and o.kind == "exit"]
    assert state(app, x) == "working"
    # New entries are refused at approval while halted.
    assert app.approvals._is_halted() is True


# --- ruling tests -----------------------------------------------------------------------

async def test_halt_and_resume_flag(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    app = make_app(tmp_path, clock)
    await app.start()
    cmds = app.fake_notes.commands
    assert set(cmds) == {"status", "positions", "halt", "resume", "journal"}
    await cmds["halt"]()
    assert app.approvals._is_halted()
    assert "halt" in (await cmds["status"]()).lower()
    reply = await cmds["resume"]()
    assert app.store.get_flag("halt") is None
    assert not app.approvals._is_halted()
    assert "resum" in reply.lower()


async def test_drawdown_latch_persists_until_resume(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    fb = FlakyBroker(nav=8_500.0)
    app = make_app(tmp_path, clock, fb)
    app.store.record_nav(date(2026, 12, 1), 10_000.0)
    app.store.record_nav(date(2026, 12, 8), 8_600.0)
    await app.start()
    await app.check_drawdown()
    assert app.store.get_flag("halt") == "drawdown"
    assert "drawdown" in app.fake_notes.joined().lower()
    fb.nav = 9_500.0  # back above the halt level: still latched
    await app.check_drawdown()
    assert app.store.get_flag("halt") == "drawdown"
    fb.nav = 8_500.0
    await app.fake_notes.commands["resume"]()
    assert app.store.get_flag("halt") is None
    await app.check_drawdown()  # rebased: the same NAV does not re-latch at once
    assert app.store.get_flag("halt") is None
    fb.nav = 7_500.0  # a fresh 10%+ drawdown from the rebased mark latches again
    await app.check_drawdown()
    assert app.store.get_flag("halt") == "drawdown"


async def test_drawdown_latch_skips_proposals(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 9, 40))
    fb = FlakyBroker(nav=8_000.0)
    app = make_app(tmp_path, clock, fb)
    app.store.record_nav(date(2026, 12, 1), 10_000.0)
    ran: list = []

    async def proposals():
        ran.append("proposals")

    app.cycle.proposals = proposals  # type: ignore[method-assign]
    clock.until = ny(2026, 12, 8, 9, 50)
    await app.run()
    assert ran == []
    assert app.store.get_flag("halt") == "drawdown"


async def test_backfill_updates_agent_held(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    fb = FlakyBroker()
    app = make_app(tmp_path, clock, fb)
    p = entry(state="working")
    app.store.save_proposal(p)
    entry_id, _ = await fb.place_entry(p)  # placed before the restart
    await fb.emit_fill(entry_id, qty=4, price=100.0, deliver=False)  # filled while down
    assert app.executor.agent_held(STK) == 0
    await app.start()
    assert app.executor.agent_held(STK) == 4
    assert state(app, p) == "working"
    await app.reconcile()  # idempotent: the same execution is not recorded twice
    assert len(app.store.list_events("fill")) == 1
    assert app.executor.agent_held(STK) == 4


async def test_stuck_executing_and_working_are_recovered(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    fb = FlakyBroker()
    app = make_app(tmp_path, clock, fb)
    adopt = entry(state="executing")
    full = entry(state="executing", instrument=MSFT, qty=5)
    lost = entry(state="executing", instrument=Instrument(kind="STK", symbol="NVDA"))
    w_lost = entry(state="working", instrument=Instrument(kind="STK", symbol="AMD"))
    w_full = entry(state="working", instrument=Instrument(kind="STK", symbol="META"), qty=2)
    stale = entry(state="approved", instrument=Instrument(kind="STK", symbol="ORCL"))
    for p in (adopt, full, lost, w_lost, w_full, stale):
        app.store.save_proposal(p)
    await fb.place_entry(adopt)  # its orders reached IB before the crash
    (full_id, _) = await fb.place_entry(full)
    await fb.emit_fill(full_id, qty=5, price=100.0, deliver=False)
    (wf_id, _) = await fb.place_entry(w_full)
    await fb.emit_fill(wf_id, qty=2, price=100.0, deliver=False)

    await app.start()

    assert state(app, adopt) == "working"
    assert state(app, full) == "filled"
    assert state(app, lost) == "failed"
    assert state(app, w_lost) == "failed"
    assert state(app, w_full) == "filled"
    assert state(app, stale) == "failed"
    assert len(fb.placed_entries) == 3  # nothing re-sent
    notes = app.fake_notes.joined()
    assert "lost in restart" in notes and "NVDA" in notes and "AMD" in notes
    notes_tr = [e for e in app.store.list_events("transition") if e["id"] == lost.id]
    assert notes_tr[-1]["note"] == "lost in restart"


async def test_missing_stop_is_rearmed_at_reconcile(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    fb = FlakyBroker()
    p = entry(state="working")
    entry_id, stop_id = await fb.place_entry(p)
    await fb.emit_fill(entry_id, qty=10, price=100.0)
    # The owner cancelled the stop while the agent was down: no status ever reaches us.
    await fb.emit_order_status(stop_id, "Cancelled")
    app = make_app(tmp_path, clock, fb)
    app.store.save_proposal(p)
    await app.start()
    ((ref, new_id),) = fb.placed_stops
    assert ref == p.order_ref
    assert (fb.order(new_id).qty, fb.order(new_id).price) == (10, 95.0)
    notes = app.fake_notes.joined()
    assert "UNPROTECTED AAPL" in notes and "re-armed" in notes
    assert state(app, p) == "filled"


async def test_unknown_agent_order_is_reported_not_cancelled(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    fb = FlakyBroker()
    fb.add_open_order(OpenOrder(order_ref="pm-zzz", ib_order_id=500, instrument=STK,
                                side="BUY", qty=1, filled=0, kind="entry", price=100.0))
    app = make_app(tmp_path, clock, fb)
    await app.start()
    assert "pm-zzz" in app.fake_notes.joined()
    assert fb.cancelled == []


async def test_account_safety_error_never_reconnects(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    fb = FlakyBroker(account="U999")
    app = make_app(tmp_path, clock, fb)
    fb.mandate = app.settings.mandate  # real account check: U999 is not a paper account
    ran: list = []
    record_jobs(app, ran)
    clock.until = ny(2026, 12, 8, 16, 45)
    await app.run()
    assert fb.connects == 1
    assert ran == []
    assert "AccountSafetyError" in app.fake_notes.joined()


async def test_account_safety_error_after_disconnect_stops_jobs(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    fb = FlakyBroker()
    app = make_app(tmp_path, clock, fb)
    fb.mandate = app.settings.mandate
    ran: list = []
    record_jobs(app, ran)

    async def swap_account():
        fb.account = "U999"  # the gateway came back logged into a live account
        await fb.emit_disconnect()

    clock.at(ny(2026, 12, 8, 12, 0), swap_account)
    clock.until = ny(2026, 12, 8, 16, 45)
    await app.run()
    assert fb.connects == 2
    assert ran == []  # 12:30 onwards never ran
    assert "AccountSafetyError" in app.fake_notes.joined()


async def test_job_exception_does_not_kill_loop(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 9, 50))  # started after proposals: never back-run
    app = make_app(tmp_path, clock)
    ran: list = []
    record_jobs(app, ran)

    async def boom():
        raise RuntimeError("kaput")

    app.jobs["review"] = boom
    clock.until = ny(2026, 12, 9, 8, 31)
    await app.run()
    names = [n for n, _ in ran]
    assert names == ["eod_cancel", "journal", "morning"]  # 12:30/15:00 reviews raised
    assert app.fake_notes.joined().count("review failed") == 2
    assert ran[-1][1] >= ny(2026, 12, 9, 8, 30)  # the next day's timetable was built


async def test_expire_due_runs_every_minute(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    app = make_app(tmp_path, clock)
    p = entry(state="pending", created_at=ny(2026, 12, 8, 10, 40).astimezone(UTC))
    app.store.save_proposal(p)
    clock.until = ny(2026, 12, 8, 11, 12)
    await app.run()
    assert state(app, p) == "expired"
    assert max(clock.sleeps) <= 60


async def test_shutdown_drains_then_stops_telegram_then_disconnects(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    app = make_app(tmp_path, clock)
    clock.until = ny(2026, 12, 8, 11, 2)
    await app.run()
    assert app.fake_notes.events == ["start", "stop"]
    assert not app.fake_broker.is_connected()
    assert (tmp_path / "logs" / "pm-agent.log").exists()


async def test_status_positions_journal(tmp_path):
    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    fb = FlakyBroker(nav=12_345.0)
    app = make_app(tmp_path, clock, fb)
    p = entry(state="working")
    app.store.save_proposal(p)
    entry_id, _ = await fb.place_entry(p)
    await fb.emit_fill(entry_id, qty=10, price=100.0, deliver=False)
    fb.add_position(Position(instrument=STK, qty=15, avg_cost=100.0,
                             market_value_usd=1500.0, risk_usd=1500.0))  # 5 are manual
    await app.start()
    cmds = app.fake_notes.commands
    status = await cmds["status"]()
    assert "paper" in status and "DU123" in status and "12,345" in status
    assert "halt: none" in status.lower()
    positions = await cmds["positions"]()
    assert "AAPL" in positions and "agent 10" in positions and "manual 5" in positions
    assert "no journal" in (await cmds["journal"]()).lower()
    app.store.save_journal(date(2026, 12, 8), "kept the stops")
    assert "kept the stops" in await cmds["journal"]()


async def test_stop_status_during_reconcile_waits_for_backfill(tmp_path):
    """The agent's position was exited while it was down (its OCA stop cancelled by IB);
    the owner holds 10 shares of their own. A stale stop-cancel report arriving mid-
    reconcile must not re-arm a stop over the owner's shares: it is handled only after
    the backfill has recorded the exit fill."""
    from pm_agent.broker.base import OrderUpdate

    class StaleStatusBroker(FlakyBroker):
        stale: OrderUpdate | None = None

        async def executions(self, since):
            if self.stale is not None:  # IB reports the old cancel while we read fills
                up, self.stale = self.stale, None
                for cb in self._status_cbs:
                    await cb(up)
            return await super().executions(since)

    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    fb = StaleStatusBroker()
    p = entry(state="filled")
    entry_id, stop_id = await fb.place_entry(p)
    await fb.emit_fill(entry_id, qty=10, price=100.0)
    x = entry(state="working", kind="exit", side="SELL", qty=10, stop_price=None)
    exit_id, oca_stop = await fb.place_exit(x)
    await fb.emit_fill(exit_id, qty=10, price=101.0, deliver=False)  # OCA stop gone too
    fb.add_position(Position(instrument=STK, qty=10, avg_cost=90.0,
                             market_value_usd=1000.0, risk_usd=1000.0))  # the owner's
    fb.stale = OrderUpdate(order_ref=p.order_ref, ib_order_id=oca_stop, status="Cancelled",
                           filled=0, remaining=10, avg_fill_price=0, kind="stop")
    app = make_app(tmp_path, clock, fb)
    app.store.save_proposal(p)
    app.store.save_proposal(x)
    app.store.log_event("fill", {"id": p.id, "kind": "entry", "order": entry_id, "qty": 10,
                                 "cum_qty": 10, "price": 100.0, "ts": "x"})
    await app.start()
    assert fb.placed_stops == []
    assert "UNPROTECTED" not in app.fake_notes.joined()
    assert state(app, x) == "filled"
    assert app.executor.agent_held(STK) == 0


def test_setup_logging_rotates_and_keeps_console(tmp_path):
    import logging
    from logging.handlers import RotatingFileHandler

    from pm_agent.app import setup_logging

    root = logging.getLogger()
    try:
        setup_logging(tmp_path / "a", console=True)
        path = setup_logging(tmp_path / "b")  # App.run() calls it again without console
        mine = [h for h in root.handlers if getattr(h, "_pm_agent", False)]
        files = [h for h in mine if isinstance(h, RotatingFileHandler)]
        assert len(files) == 1 and len(mine) == 2  # one file handler, console kept
        assert (files[0].maxBytes, files[0].backupCount) == (10 * 1024 * 1024, 5)
        assert path == tmp_path / "b" / "pm-agent.log" and path.exists()
        assert logging.getLogger("httpx").level == logging.WARNING
    finally:
        for h in [h for h in root.handlers if getattr(h, "_pm_agent", False)]:
            root.removeHandler(h)
            h.close()


def test_main_module_imports():
    import pm_agent.__main__ as m

    assert callable(m.main)


async def test_disconnect_during_reconcile_reconnects_again(tmp_path):
    class DropsDuringReconcile(FlakyBroker):
        drops = 1

        async def executions(self, since):
            if self.drops:
                self.drops -= 1
                await self.emit_disconnect()  # the link drops while we reconcile
            return await super().executions(since)

    clock = FakeClock(ny(2026, 12, 8, 11, 0))
    fb = DropsDuringReconcile()
    app = make_app(tmp_path, clock, fb)
    await app.start()
    assert fb.connects == 2
    assert fb.is_connected() and app._connected
