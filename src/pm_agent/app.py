"""The running service (spec §8, §9): wiring, startup/reconnect reconciliation, owner
commands, the job loop and graceful shutdown.

Startup: build everything, start Telegram (so connection problems can be reported),
connect to IB (the account check refuses a wrong account), reconcile, then loop over
today's timetable (``scheduler.todays_jobs``) and expire stale proposals every minute.
Jobs run one at a time; a job that raises is logged and notified and the loop goes on.
Started mid-day, only jobs still ahead run (proposals are never back-run; the expiry
sweep runs with the reconcile instead).

Disconnects: jobs pause, the loop reconnects with exponential backoff (capped at 60 s)
and reconciles before any job runs again; an outage over 5 minutes in market hours is
alerted. ``AccountSafetyError`` / ``BrokerModeError`` on (re)connect are never retried:
the owner is notified and jobs stay stopped until the agent is restarted.

Reconcile (IB is the source of truth):
1. Backfill: every agent execution IB reports that is not yet a store fill event goes
   through ``Executor.on_fill``, so agent-held quantities are right before anything
   uses them.
2. Proposals left ``executing``/``working`` are recovered, never blindly re-sent: a live
   order ⇒ ``working``; fills recorded ⇒ ``filled``; neither ⇒ ``failed`` + notify.
   ``approved`` but never executed (crash between approve and execute) ⇒ ``failed``
   at startup.
3. Agent orders unknown to the store, or live for a proposal that is no longer working,
   are reported (never cancelled).
4. While halted (/halt or drawdown), working agent entries are cancelled (a /halt
   during an outage could not reach IB).
5. Every agent STK/FUT holding must have live agent stops (re-armed if not).
Only then are order-status callbacks handed to the executor (buffered until then): the
executor's memory of its own stop cancels is lost on restart, and a stale cancel report
must not trigger a re-arm before the stop check has run. A reconcile that fails leaves
them buffered; the next successful one replays them after its own stop check.
6. Last, in market hours, the option expiry sweep runs: it never waits for the 09:45
   job (skipped when late, never back-run). It also runs at every review.

An approved entry is sent only once IB is connected and reconciled, and only if no halt
(owner or drawdown, re-checked at that moment) was set while it waited. A loop iteration
that raises outside a job is logged and notified; the loop goes on.

Halt: the store flag ``halt`` ("owner" from /halt, "drawdown" when the drawdown halt
trips). While set, approvals refuse entries and the proposals job is skipped. The
drawdown halt latches until /resume, which also rebases the high-water mark to the
current NAV so the same drawdown does not re-latch at once.
"""

import asyncio
import contextlib
import json
import logging
import math
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from pm_agent.approval.lifecycle import Approvals
from pm_agent.broker.base import (
    AccountSafetyError,
    Broker,
    BrokerModeError,
    FillEvent,
    OrderUpdate,
    is_agent_ref,
)
from pm_agent.config import Settings, load_settings
from pm_agent.cycle import PMCycle
from pm_agent.data.universe import load_universe
from pm_agent.execution.executor import Executor
from pm_agent.models import Instrument, Portfolio
from pm_agent.research import vol_log
from pm_agent.risk.limits import load_us_etfs, trading_halted
from pm_agent.scheduler import NY, market_open, todays_jobs
from pm_agent.store import Store

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]  # project root (src/pm_agent/app.py)
LOG_FILE = "pm-agent.log"
LOG_MAX_BYTES = 10 * 1024 * 1024
LOG_BACKUPS = 5
HALT = "halt"
FX_FLAG = "fx_last_good"  # last good base->USD rate (set_flag is audited: saved sparingly)
TICK_S = 60.0  # approvals.expire_due cadence and the longest loop sleep
BACKOFF_START_S = 1.0
BACKOFF_CAP_S = 60.0
OUTAGE_ALERT = timedelta(minutes=5)
LATE_PROPOSALS = timedelta(minutes=30)  # later than this, only before the first review
LINK_GRACE = timedelta(minutes=2)  # IB's nightly resets drop the link for seconds
DRAIN_TIMEOUT_S = 30.0
APPROVED_WAIT_S = 60.0  # an approval waits this long for IB to be connected and reconciled
HALT_SEND_WAIT_S = 15.0  # /halt waits this long for an entry being sent to be placed
_OPEN_STATES = {"pending", "approved", "executing", "working"}

Commands = dict[str, Callable[[], Awaitable[str]]]


# --- logging ----------------------------------------------------------------------------

def setup_logging(log_dir: Path, console: bool = False) -> Path:
    """Rotating ``<log_dir>/pm-agent.log`` (10 MB × 5), plus stderr if ``console``.
    Idempotent: replaces its own file handler; keeps an earlier console handler unless
    ``console`` adds a new one. httpx/httpcore are held at WARNING: their INFO lines
    carry the Telegram bot token in the URL."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / LOG_FILE
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "_pm_agent", False) and (console or isinstance(h, RotatingFileHandler)):
            root.removeHandler(h)
            h.close()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers: list[logging.Handler] = [
        RotatingFileHandler(path, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS,
                            encoding="utf-8")]
    if console:
        handlers.append(logging.StreamHandler())
    for h in handlers:
        h.setFormatter(fmt)
        h._pm_agent = True  # type: ignore[attr-defined]
        root.addHandler(h)
    root.setLevel(logging.INFO)
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return path


# --- production factories (imported lazily: tests never build them) ---------------------

def _ib_broker(settings: Settings) -> Broker:
    from pm_agent.broker.ib import IBBroker

    return IBBroker(settings.mandate)  # fx persistence is wired in App.build


def _telegram(secrets: Any, commands: Commands,
              portfolio_fn: Callable[[], Awaitable[Portfolio]]) -> Any:
    from pm_agent.approval.telegram_bot import TelegramNotifier

    return TelegramNotifier(secrets.telegram_bot_token, secrets.telegram_chat_id, commands,
                            portfolio_fn)


def _claude(store: Store, settings: Settings) -> Any:
    from pm_agent.brain.client import ClaudeLLM

    return ClaudeLLM(store, settings)


def _secrets() -> Any:
    from pm_agent.config import Secrets

    return Secrets(_env_file=ROOT / ".env")  # type: ignore[call-arg]


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _cap(agent: float, held: float) -> float:
    """Agent units the broker confirms: same sign, smaller magnitude."""
    if agent == 0 or held == 0 or (agent > 0) != (held > 0):
        return 0
    return agent if abs(agent) <= abs(held) else held


def _fmt_span(d: timedelta) -> str:
    s = int(d.total_seconds())
    return f"{s // 60}m{s % 60:02d}s"


class App:
    def __init__(
        self,
        cfg_dir: Path = ROOT / "config",
        *,
        db_path: Path | str = ROOT / "data" / "pm-agent.sqlite",
        log_dir: Path = ROOT / "logs",
        secrets: Callable[[], Any] = _secrets,
        broker_factory: Callable[[Settings], Broker] = _ib_broker,
        notifier_factory: Callable[..., Any] = _telegram,
        llm_factory: Callable[[Store, Settings], Any] = _claude,
        clock: Callable[[], datetime] = _utcnow,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        econ_fn: Callable[..., Awaitable[list[str]]] | None = None,
        earnings_fn: Callable[..., Awaitable[dict]] | None = None,
    ) -> None:
        self.cfg_dir = Path(cfg_dir)
        self._db_path = db_path
        self._log_dir = Path(log_dir)
        self._secrets_fn = secrets
        self._broker_factory = broker_factory
        self._notifier_factory = notifier_factory
        self._llm_factory = llm_factory
        self.clock = clock
        self._stop_event = asyncio.Event()
        self._sleep = sleep or self._interruptible_sleep
        self._econ_fn = econ_fn
        self._earnings_fn = earnings_fn
        self._built = False
        self._stopping = False
        self._connected = False
        self._was_connected = False
        self._fatal: str | None = None
        self._down_since: datetime | None = None
        self._outage_alerted = False
        self._reconcile_alerted = False  # once per outage, not once per retry
        self._link_lost_since: datetime | None = None
        self._ready = asyncio.Event()  # connected and reconciled: approvals may execute
        self._status_ready = False
        self._status_buffer: list[OrderUpdate] = []
        self._reconciled_once = False
        self._inflight: set[str] = set()  # approved proposals being executed
        self._sending: set[str] = set()  # of those, the ones inside executor.execute
        self._queue: list[tuple[datetime, str]] = []
        self._day = None
        self.account = ""
        self.jobs: dict[str, Callable[[], Awaitable[None]]] = {}

    # -- wiring ------------------------------------------------------------------------

    def build(self) -> None:
        if self._built:
            return
        self.settings = load_settings(self.cfg_dir)
        secrets = self._secrets_fn()
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self.store = Store(self._db_path)
        self.broker = self._broker_factory(self.settings)
        attach = getattr(self.broker, "attach_fx_store", None)
        if attach is not None:  # last good FX rate survives a weekend restart
            attach(self._load_fx, self._save_fx)
        self.llm = self._llm_factory(self.store, self.settings)
        self.commands: Commands = {
            "status": self.cmd_status, "positions": self.cmd_positions,
            "halt": self.cmd_halt, "resume": self.cmd_resume, "journal": self.cmd_journal,
        }
        self.notifier = self._notifier_factory(secrets, self.commands, self._portfolio)
        # Approvals needs the executor's execute and the executor needs approvals.submit:
        # on_approved is this App's method, which late-binds to self.executor.
        self.approvals = Approvals(
            self.store, self.broker, self.settings, self.notifier, self.clock,
            self._portfolio, load_us_etfs(self.cfg_dir), self._on_approved,
            owner_chat_id=secrets.telegram_chat_id,
            is_halted=lambda: self.store.get_flag(HALT) is not None,
        )
        self.executor = Executor(self.broker, self.store, self.notifier, self.settings,
                                 self.approvals.submit, self.clock)
        extra: dict[str, Any] = {}
        if self._econ_fn is not None:
            extra["econ_fn"] = self._econ_fn
        if self._earnings_fn is not None:
            extra["earnings_fn"] = self._earnings_fn
        self.cycle = PMCycle(self.settings, self.broker, self.llm, self.store,
                             self.approvals, self.executor, self.clock,
                             notifier=self.notifier, cfg_dir=self.cfg_dir, **extra)
        self.notifier.attach(self.approvals)
        self.broker.on_fill(self._on_fill)
        self.broker.on_order_status(self._on_order_status)
        self.broker.on_disconnect(self._on_disconnect)
        # Looked up at call time, so tests can swap cycle/executor methods.
        self.jobs = {"morning": self._job_morning, "proposals": self._job_proposals,
                     "review": self._job_review, "eod_cancel": self._job_eod_cancel,
                     "journal": self._job_journal}
        self._built = True

    async def _portfolio(self) -> Portfolio:
        return await self.cycle.portfolio()

    async def _notify(self, text: str) -> None:
        try:
            await self.notifier.send(text)
        except Exception:
            log.exception("notification failed")

    def _today(self):
        return self.clock().astimezone(NY).date()

    async def _on_approved(self, proposal_id: str) -> None:
        """Execute an approved proposal once IB is connected and reconciled."""
        self._inflight.add(proposal_id)
        try:
            if not self._ready.is_set():
                try:
                    await asyncio.wait_for(self._ready.wait(), APPROVED_WAIT_S)
                except TimeoutError:
                    if self.store.transition(proposal_id, {"approved"}, "failed",
                                             note="IB unavailable after approval; not sent"):
                        await self._notify(f"Proposal {proposal_id[:8]} approved but IB is "
                                           "unavailable; nothing was sent.")
                    return
            if not await self._entry_allowed(proposal_id):
                return
            self._sending.add(proposal_id)
            try:
                await self.executor.execute(proposal_id)
            finally:
                self._sending.discard(proposal_id)
        finally:
            self._inflight.discard(proposal_id)

    async def _entry_allowed(self, proposal_id: str) -> bool:
        """Last gate before an approved entry is sent: a /halt or a drawdown halt that
        landed while the approval waited means it is not sent (approved → failed)."""
        p = self.store.get_proposal(proposal_id)
        if p is None or p.kind != "entry":
            return True
        try:
            await self.check_drawdown()
        except Exception as e:  # a hard limit that cannot be checked fails closed
            log.exception("pre-send drawdown check failed for %s", proposal_id)
            if self.store.transition(proposal_id, {"approved"}, "failed",
                                     note="drawdown check error"):
                await self._notify(f"Proposal {proposal_id[:8]} ({p.instrument.symbol}) not "
                                   f"sent: the drawdown check failed ({type(e).__name__}: "
                                   f"{e}).")
            return False
        halt = self.store.get_flag(HALT)
        if halt is None:
            return True
        if self.store.transition(proposal_id, {"approved"}, "failed",
                                 note=f"halted before send ({halt})"):
            await self._notify(f"Proposal {proposal_id[:8]} ({p.instrument.symbol}) not sent: "
                               f"trading halted ({halt}) after it was approved.")
        return False

    async def _on_fill(self, ev: FillEvent) -> None:
        # Before reconcile the stop check would run on un-backfilled quantities; the
        # reconcile's verify_stops covers those fills instead.
        await self.executor.on_fill(ev, check_stop=self._ready.is_set())

    async def _on_order_status(self, u: OrderUpdate) -> None:
        if not self._status_ready:
            self._status_buffer.append(u)  # handled after the reconcile stop check
            return
        await self.executor.on_order_status(u)

    async def _open_status_gate(self) -> None:
        self._status_ready = True
        while self._status_buffer:
            u = self._status_buffer.pop(0)
            try:
                await self.executor.on_order_status(u)
            except Exception:
                log.exception("buffered order status %s failed", u.ib_order_id)

    # -- connection --------------------------------------------------------------------

    async def _on_disconnect(self) -> None:
        if self._stopping or self._fatal or not self._connected:
            return
        self._mark_down()
        log.warning("IB disconnected; jobs paused")
        await self._notify(f"IB gateway disconnected at "
                           f"{self._down_since.astimezone(NY):%H:%M} NY; jobs paused, "
                           "reconnecting. Stops at IB stay live.")

    def _mark_down(self) -> None:
        self._connected = False
        self._ready.clear()
        self._status_ready = False
        self._down_since = self.clock()
        self._outage_alerted = False
        self._reconcile_alerted = False
        self._link_lost_since = None

    async def _link_alive(self) -> bool:
        """Whether IB answers. If not, drop the connection so the loop reconnects, and
        keep the queued jobs for when it is back."""
        if await self.broker.link_ok():
            return True
        if self._connected and not self._stopping and not self._fatal:
            self._mark_down()
            log.warning("IB link is dead behind a connected gateway; jobs paused")
            await self._notify("IB link is dead: the gateway is running but IB does not "
                               "answer. Jobs wait and run once it is back. If this lasts, "
                               "check whether the gateway needs you to log in.")
            with contextlib.suppress(Exception):
                await self.broker.disconnect()
        return False

    async def _check_reported_loss(self) -> None:
        """Between jobs, act on a link loss IB reported, unless it clears quickly."""
        if not self.broker.link_lost():
            self._link_lost_since = None
        elif self._link_lost_since is None:
            self._link_lost_since = self.clock()
        elif self.clock() - self._link_lost_since >= LINK_GRACE:
            self._link_lost_since = None
            await self._link_alive()

    async def _maybe_alert_outage(self) -> None:
        now = self.clock()
        if (self._outage_alerted or self._down_since is None
                or now - self._down_since < OUTAGE_ALERT or not market_open(now)):
            return
        self._outage_alerted = True
        await self._notify(f"IB gateway DOWN for {_fmt_span(now - self._down_since)} in "
                           "market hours; still reconnecting. No jobs run until it is back.")

    async def _recover(self) -> None:
        """Connect (with backoff) and reconcile. Returns connected and reconciled, or
        with ``_fatal`` set (account/mode safety error: never retried), or stopping."""
        if self._down_since is None:
            self._down_since = self.clock()
        delay = BACKOFF_START_S
        while not self._stopping:
            try:
                self.account = await self.broker.connect()
            except (AccountSafetyError, BrokerModeError) as e:
                self._fatal = f"{type(e).__name__}: {e}"
                log.critical("refusing to run: %s", self._fatal)
                await self._notify(f"STOPPED: {self._fatal}. Not reconnecting; all "
                                   "scheduled jobs are stopped. Fix the gateway login or the "
                                   "mandate, then restart the agent.")
                return
            except Exception as e:
                log.warning("IB connect failed (%s: %s); retry in %gs",
                            type(e).__name__, e, delay)
                await self._maybe_alert_outage()
                await self._sleep(delay)
                delay = min(delay * 2, BACKOFF_CAP_S)
                continue
            try:
                await self.reconcile()
            except Exception as e:
                log.exception("reconcile failed")
                if not self._reconcile_alerted:
                    self._reconcile_alerted = True
                    await self._notify(f"Reconcile after connecting failed "
                                       f"({type(e).__name__}: {e}); retrying.")
                await self._maybe_alert_outage()
                with contextlib.suppress(Exception):
                    await self.broker.disconnect()
                await self._sleep(delay)
                delay = min(delay * 2, BACKOFF_CAP_S)
                continue
            if not await self.broker.link_ok():  # dropped again while reconciling
                log.warning("IB link lost during reconcile; reconnecting")
                with contextlib.suppress(Exception):
                    await self.broker.disconnect()
                await self._sleep(delay)
                delay = min(delay * 2, BACKOFF_CAP_S)
                continue
            down = self.clock() - self._down_since
            self._connected = True
            self._ready.set()
            m = self.settings.mandate
            if self._was_connected:
                await self._notify(f"IB reconnected after {_fmt_span(down)}; reconciled. "
                                   "Jobs resume.")
            else:
                await self._notify(f"pm-agent started: mode {m.mode}, account "
                                   f"{self.account}; reconciled.")
            self._was_connected = True
            self._down_since = None
            self._outage_alerted = False
            return

    # -- reconcile ---------------------------------------------------------------------

    async def reconcile(self) -> None:
        """IB is the truth: backfill fills, recover stuck proposals, report unknown
        orders, verify stops; then enable stop-status handling (see module doc)."""
        self._status_ready = False
        # No try/finally: if any step fails, statuses stay buffered (the gate stays shut)
        # until a later reconcile succeeds, whose stop check supersedes them.
        await self._backfill()
        orders = await self.broker.open_orders()
        await self._recover_proposals(orders, startup=not self._reconciled_once)
        await self._report_orders(orders)
        await self._halt_cancel()
        await self.executor.verify_stops()
        await self._report_positions()
        self._reconciled_once = True
        await self._open_status_gate()
        # The expiry sweep must not hang on the 09:45 job (skipped when late, not
        # back-run after a restart). Market hours only: it needs live quotes.
        if market_open(self.clock()):
            await self._guard("expiry_sweep", self._expiry_sweep)

    async def _expiry_sweep(self) -> None:
        await self.executor.expiry_sweep(self._today())

    async def _halt_cancel(self) -> None:
        """While halted, no agent entry may stay working: a /halt during an outage could
        not cancel them, so every reconcile does (the /halt path: partial fills keep a
        stop sized to the fill). Raises only if the open orders cannot be read."""
        halt = self.store.get_flag(HALT)
        if halt is None:
            return
        n = await self.executor.cancel_working_entries("HALT")
        if n:
            await self._notify(f"Halted ({halt}): cancelled {n} working agent "
                               f"entr{'y' if n == 1 else 'ies'} at reconcile.")

    async def _backfill(self) -> None:
        before = len(self.store.list_events("fill"))
        for ev in await self.broker.executions(None):
            if is_agent_ref(ev.order_ref):
                await self.executor.on_fill(ev, check_stop=False)  # deduped there
        added = len(self.store.list_events("fill")) - before
        if added:
            log.info("reconcile: backfilled %d fill(s)", added)
            self.store.log_event("fills_backfilled", {"count": added})

    async def _recover_proposals(self, orders, startup: bool) -> None:
        states = {"executing", "working"} | ({"approved"} if startup else set())
        for p in self.store.list_proposals(states):
            if p.id in self._inflight:
                continue  # an approval being executed right now: not stuck
            sym, short = p.instrument.symbol, p.id[:8]
            if p.state == "approved":
                if self.store.transition(p.id, {"approved"}, "failed",
                                         note="approved but not executed before restart"):
                    await self._notify(f"FAILED {p.kind} {sym} ({short}): approved but not "
                                       "executed before the restart; nothing was sent. "
                                       "It will be proposed again if still valid.")
                continue
            role = "entry" if p.kind == "entry" else "exit"
            live = [o.ib_order_id for o in orders
                    if o.order_ref == p.order_ref and o.kind == role]
            done = self.executor.filled_qty(p.id, role)
            if live:
                if self.store.transition(p.id, {"executing"}, "working",
                                         note=f"adopted open orders {live} at reconcile"):
                    self.store.log_event("order_adopted", {"id": p.id, "orders": live})
                continue
            if done >= p.qty:
                self.store.transition(p.id, {"executing", "working"}, "filled",
                                      note="filled (reconciled)")
                continue
            if done > 0:
                if self.store.transition(p.id, {"executing", "working"}, "filled",
                                         note=f"partial {done:g}/{p.qty} filled; order gone "
                                              "(reconciled)"):
                    await self._notify(f"{p.kind} {sym} ({short}): {done:g}/{p.qty} filled, "
                                       "no order left at IB; recorded as filled.")
                continue
            note = ("lost in restart" if p.state == "executing"
                    else "no broker order and no fills at reconcile")
            if self.store.transition(p.id, {p.state}, "failed", note=note):
                await self._notify(f"FAILED {p.kind} {p.side} {p.qty} {sym} ({short}): {note}; "
                                   "nothing is working at IB for it.")

    async def _report_orders(self, orders) -> None:
        reported: set[str] = set()
        for o in orders:
            if not is_agent_ref(o.order_ref) or o.order_ref in reported:
                continue
            p = self.store.get_proposal(o.order_ref.removeprefix("pm-"))
            if p is None:
                reported.add(o.order_ref)
                ids = [x.ib_order_id for x in orders if x.order_ref == o.order_ref]
                await self._notify(f"Unknown agent order {o.order_ref} at IB "
                                   f"({o.instrument.symbol}, orders {ids}): not in the local "
                                   "store; left untouched. Check it in TWS.")
            elif o.kind != "stop" and p.state not in {"executing", "working"}:
                reported.add(o.order_ref)
                await self._notify(f"Agent {o.kind} order {o.ib_order_id} ({o.order_ref}, "
                                   f"{o.instrument.symbol}) is live at IB but its proposal is "
                                   f"{p.state}; left untouched. Check it in TWS.")

    def _load_fx(self) -> tuple[float, datetime] | None:
        raw = self.store.get_flag(FX_FLAG)
        if raw is None:
            return None
        d = json.loads(raw)
        return float(d["rate"]), datetime.fromisoformat(d["ts"])

    def _save_fx(self, rate: float, ts: datetime) -> None:
        self.store.set_flag(FX_FLAG, json.dumps({"rate": rate, "ts": ts.isoformat()}))

    async def _report_positions(self) -> None:
        """Informational only: a failure (e.g. no FX rate, a ValueError) is logged and
        must not fail the reconcile nor drop a healthy IB connection."""
        try:
            positions = await self.broker.positions()
        except (ConnectionError, TimeoutError, asyncio.TimeoutError):
            raise  # a real link problem: the reconcile fails and reconnects
        except Exception:
            log.exception("reconcile: could not read positions; skipping the position check")
            return
        seen: set[Instrument] = set()
        for p in self.store.list_proposals():
            inst = p.instrument
            if p.kind != "entry" or inst in seen:
                continue
            seen.add(inst)
            agent = self.executor.agent_held(inst)
            confirmed = self.executor.agent_qty(inst, positions)
            if agent != confirmed:
                await self._notify(f"Reconcile: the agent's fills say {agent} {inst.symbol} "
                                   f"({inst.kind}) but IB confirms {confirmed}; IB's number is "
                                   "used for stops, exits and reviews.")

    # -- halt / drawdown ---------------------------------------------------------------

    def _drawdown_reason(self, pf: Portfolio) -> str | None:
        # trading_halted reports the daily-loss halt first; only the drawdown latches.
        limits = self.settings.limits.model_copy(update={"daily_loss_halt_pct": math.inf})
        reason = trading_halted(pf, limits)
        return reason if reason and reason.startswith("drawdown") else None

    async def check_drawdown(self) -> str | None:
        """Latch the halt flag when the drawdown halt trips (until /resume)."""
        reason = self._drawdown_reason(await self.cycle.portfolio())
        if reason and self.store.get_flag(HALT) is None:
            self.store.set_flag(HALT, "drawdown")
            log.warning("drawdown halt latched: %s", reason)
            await self._notify(f"HALT latched: {reason}. Stops and exits stay; reviews go "
                               "on. /resume lifts it and resets the drawdown baseline.")
        return reason

    # -- commands ----------------------------------------------------------------------

    async def cmd_halt(self) -> str:
        if self.store.get_flag(HALT) is None:
            self.store.set_flag(HALT, "owner")
        # Approvals not yet sent now fail at the halt gate; one already being sent may
        # place its entry any moment: give it a few seconds so it is cancelled below.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + HALT_SEND_WAIT_S
        while self._sending and loop.time() < deadline:
            await asyncio.sleep(0.05)
        sending = sorted(self._sending)
        still = (f" Still being sent after {HALT_SEND_WAIT_S:g}s: "
                 f"{', '.join(i[:8] for i in sending)}; check them and /halt again."
                 if sending else "")
        try:
            n = await self.executor.cancel_working_entries("HALT")
        except Exception as e:
            log.exception("/halt cancel failed")
            return (f"HALTED: no new entries. Cancelling working entries FAILED "
                    f"({type(e).__name__}: {e}); /halt again once IB is back.{still}")
        return (f"HALTED: no new entries; {n} working entr{'y' if n == 1 else 'ies'} "
                f"cancelled. Protective stops and exits stay. /resume to lift.{still}")

    async def cmd_resume(self) -> str:
        prev = self.store.get_flag(HALT)
        extra = ""
        try:
            pf = await self.cycle.portfolio()
            reason = self._drawdown_reason(pf)
            if reason:
                self.store.rebase_high_water(self._today(), pf.nav_usd)
                extra = (f" Drawdown baseline reset to NAV {pf.nav_usd:,.2f} USD "
                         f"(was: {reason}).")
        except Exception as e:
            extra = (f" Could not check the drawdown ({type(e).__name__}); if it still "
                     "applies, the halt will latch again.")
        self.store.set_flag(HALT, None)
        was = f"was halted: {prev}" if prev else "was not halted"
        return f"RESUMED: new entries allowed ({was}).{extra}"

    async def cmd_status(self) -> str:
        m = self.settings.mandate
        try:
            nav = f"{await self.broker.nav_usd():,.2f} USD"
        except Exception as e:
            nav = f"unavailable ({type(e).__name__})"
        counts: dict[str, int] = {}
        for p in self.store.list_proposals(_OPEN_STATES):
            counts[p.state] = counts.get(p.state, 0) + 1
        detail = ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
        ib = ("STOPPED: " + self._fatal if self._fatal
              else "connected" if self._connected else "DISCONNECTED, reconnecting")
        return (f"pm-agent | mode: {m.mode} | account: {self.account or '?'} | NAV: {nav} | "
                f"halt: {self.store.get_flag(HALT) or 'none'} | open proposals: "
                f"{sum(counts.values())}{f' ({detail})' if detail else ''} | IB: {ib}")

    async def cmd_positions(self) -> str:
        pf = await self.cycle.portfolio()
        rows = []
        for pos in pf.positions:
            if pos.pending:
                continue  # unfilled working entries are not holdings
            agent = _cap(self.executor.agent_held(pos.instrument), pos.qty)
            rows.append(f"{pos.instrument.symbol} {pos.instrument.kind} {pos.qty:g}: "
                        f"agent {agent:g} / manual {pos.qty - agent:g}, "
                        f"MV {pos.market_value_usd:,.0f} USD")
        return "\n".join(["Positions:", *rows]) if rows else "No positions."

    async def cmd_journal(self) -> str:
        return self.store.latest_journal() or "No journal yet."

    # -- jobs --------------------------------------------------------------------------

    async def _heartbeat(self) -> None:
        try:
            nav = f"{await self.broker.nav_usd():,.2f} USD"
        except Exception as e:
            nav = f"unavailable ({type(e).__name__})"
        await self._notify(f"Heartbeat {self._today()}: mode {self.settings.mandate.mode}, "
                           f"account {self.account}, NAV {nav}, halt: "
                           f"{self.store.get_flag(HALT) or 'none'}")

    async def _job_morning(self) -> None:
        err: Exception | None = None
        try:
            await self.cycle.morning()
        except Exception as e:  # the heartbeat still goes out
            err = e
        try:
            await self.check_drawdown()
        finally:
            await self._heartbeat()
        if err is not None:
            raise err

    async def _job_proposals(self) -> None:
        """Entry proposals (unless halted), then the option expiry sweep: at 09:45 the
        market is open, so expiry closes get real quotes and the owner time to answer.
        The sweep also runs after every market-hours reconcile and at each review."""
        try:
            await self.check_drawdown()
            halt = self.store.get_flag(HALT)
            if halt:
                self.store.log_event("proposals_skipped", {"date": self._today(),
                                                           "reason": f"halt: {halt}"})
                await self._notify(f"No entry proposals: trading halted ({halt}). "
                                   "/resume to lift.")
            else:
                await self.cycle.proposals()
        finally:
            await self._expiry_sweep()

    async def _job_review(self) -> None:
        """Reviews propose exits, so nothing may skip them: a failing drawdown check is
        reported and the review goes on (entries stay gated at approval and send)."""
        try:
            try:
                await self.check_drawdown()
            except Exception as e:
                log.exception("drawdown check before review failed")
                await self._notify(f"Drawdown check failed before the review "
                                   f"({type(e).__name__}: {e}); reviewing anyway.")
            await self.cycle.review()
        finally:
            await self._expiry_sweep()

    async def _job_eod_cancel(self) -> None:
        """Cancel working entries, then check every agent stop (over/under cover is
        repaired daily, not only on reconnect)."""
        try:
            await self.executor.eod_cancel()
        finally:
            await self.executor.verify_stops()

    async def _job_journal(self) -> None:
        try:
            await self.cycle.journal()
        finally:  # log only, never raises: see research/vol_log.py
            await vol_log.record(self.broker, self.store, load_universe(
                self.cfg_dir, self.settings.mandate.allow_us_etfs))

    async def _guard(self, name: str, fn: Callable[[], Awaitable[None]]) -> bool:
        """Run ``fn``; report a failure instead of raising. True if it succeeded."""
        try:
            await fn()
            return True
        except Exception as e:
            log.exception("job %s failed", name)
            await self._notify(f"Job {name} failed: {type(e).__name__}: {e}")
            return False

    # -- loop --------------------------------------------------------------------------

    def _plan_day(self, now: datetime) -> None:
        """Today's jobs still ahead of ``now``. Earlier ones are not back-run, except a
        missed morning meeting before the first review: it runs now, and so do missed
        proposals (they need its regime), so an IB outage does not cost the day's ideas."""
        self._day = now.astimezone(NY).date()
        jobs = todays_jobs(self._day, self.settings.schedule)
        self._queue = [(t, n) for t, n in jobs if t >= now]
        past = [n for t, n in jobs if t < now]
        first_review = next((t for t, n in jobs if n == "review"), None)
        ran_today = any(ev.get("date") == self._day.isoformat()
                        for ev in self.store.list_events("regime"))
        if ("morning" in past and not ran_today and first_review is not None
                and now < first_review):
            catch_up = [n for n in ("morning", "proposals") if n in past]
            self._queue[:0] = [(now, n) for n in catch_up]
            past = [n for n in past if n not in catch_up]
            log.info("%s: catching up missed %s", self._day, catch_up)
        if past:
            log.info("%s: not running past jobs %s", self._day, past)

    def _before_first_review(self) -> bool:
        now = self.clock()
        jobs = todays_jobs(now.astimezone(NY).date(), self.settings.schedule)
        first = next((t for t, n in jobs if n == "review"), None)
        return first is not None and now < first

    async def _interruptible_sleep(self, seconds: float) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._stop_event.wait(), seconds)

    def stop(self) -> None:
        self._stopping = True
        self._stop_event.set()

    async def start(self) -> None:
        self.build()
        await self.notifier.start()
        await self._recover()
        self._plan_day(self.clock())

    async def run(self) -> None:
        setup_logging(self._log_dir)
        try:
            await self.start()
            await self._loop()
        except Exception as e:
            log.exception("pm-agent stopped by an error")
            if self._built:
                await self._notify(f"pm-agent STOPPED by an error: {type(e).__name__}: {e}")
            raise
        finally:
            await self.shutdown()

    async def _loop(self) -> None:
        self._next_expire = self.clock()
        while not self._stopping:
            try:
                await self._step()
            except Exception as e:  # never let the service die silently
                log.exception("loop iteration failed")
                await self._notify(f"pm-agent loop error: {type(e).__name__}: {e}; "
                                   "continuing.")
                await self._sleep(TICK_S)

    async def _step(self) -> None:
        if self._fatal:
            await self._sleep(TICK_S)  # jobs stay stopped; commands still answer
            return
        if not self._connected:
            await self._recover()  # reconcile happens before any job runs again
            return
        now = self.clock()
        if now.astimezone(NY).date() != self._day:
            self._plan_day(now)
        if now >= self._next_expire:
            await self._guard("expire_due", self.approvals.expire_due)
            self._next_expire = now + timedelta(seconds=TICK_S)
        await self._check_reported_loss()
        while (self._queue and self._queue[0][0] <= self.clock() and self._connected
               and not self._stopping and not self._fatal):
            if not await self._link_alive():
                return  # the job stays queued; the next step reconnects
            t, name = self._queue.pop(0)
            late = self.clock() - t
            if (name == "proposals" and late > LATE_PROPOSALS
                    and not self._before_first_review()):
                log.warning("proposals job skipped: %s late", late)
                await self._notify(f"Proposals skipped: {_fmt_span(late)} late "
                                   "(IB outage); no stale entries.")
                await self._guard("expiry_sweep", self._expiry_sweep)  # never skipped
                continue
            log.info("job %s (due %s)", name, t.astimezone(NY).strftime("%H:%M"))
            if not await self._guard(name, self.jobs[name]) and not await self._link_alive():
                self._queue.insert(0, (t, name))  # IB died under it: run it again
                return
        if self._stopping:
            return
        wake = min([self._next_expire] + ([self._queue[0][0]] if self._queue else []))
        delay = (wake - self.clock()).total_seconds()
        await self._sleep(min(max(delay, 1.0), TICK_S))

    async def shutdown(self) -> None:
        """Drain approved executions (30 s), stop Telegram, disconnect from IB."""
        self.stop()
        if not self._built:
            return
        try:
            await asyncio.wait_for(self.approvals.drain(), DRAIN_TIMEOUT_S)
        except TimeoutError:
            log.warning("shutdown: approved executions still running after %gs",
                        DRAIN_TIMEOUT_S)
        except Exception:
            log.exception("shutdown: drain failed")
        try:
            await self.notifier.stop()
        except Exception:
            log.exception("shutdown: telegram stop failed")
        try:
            await self.broker.disconnect()
        except Exception:
            log.exception("shutdown: disconnect failed")
        log.info("pm-agent stopped")

    def close(self) -> None:
        if self._built:
            self.store.close()
