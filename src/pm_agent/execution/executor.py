"""Order execution and safety sweeps (spec §7).

``execute`` sends the orders of an owner-approved proposal; ``eod_cancel`` and
``expiry_sweep`` are the scheduled safety sweeps. Every state change goes through the
store's compare-and-set ``transition``, written before the order call that follows it.

Agent-held quantity: the broker's position includes the owner's manual holdings, which
the agent never protects or closes (spec §7 ownership). What the agent holds in an
instrument is derived from the store's ``fill`` events (entry fills minus exit, expiry
close and stop fills), capped at what the broker reports. Re-arming and expiry closes are
sized to that, never to the broker total.

One agent lot per instrument (v1): an entry is refused ("add-on not supported in v1")
while the agent holds the instrument or another agent entry on it is approved, executing
or has a live order; an exit, trim or expiry close first cancels any working agent entry
on its instrument (the end-of-day path: the stop is resized to the final fill) and is
sized to what the agent then holds.

Protective stops: one invariant per instrument (``_cover``). R is the agent holding IB
confirms; S the live agent stops on the closing side (remaining qty). A settled lot needs
S == R; a working lot R <= S <= R + its entry's unfilled rest (the bracket child is sized
for the whole entry). Short: raise the lot's stop (a working entry's stop never above its
entry's size), else place one (``place_stop``; a gap beside a capped bracket child gets
its own ``stop2``). Placements are limited to ``REARM_MAX`` per entry within
``REARM_WINDOW`` (a rejected replacement must not loop). Over (``verify_stops`` only):
shrink largest first; a stop is cancelled only when R is 0 and the agent's records hold
nothing. More than one agent lot (legacy data) or stops on the other side: reported for a
manual check, nothing changed. Stops the agent cancels itself (eod at zero fill, the
broker's exit flow, the OCA stop of a fully filled exit) are remembered by order ID so
their cancel reports raise no alarm. That memory is in-process only, so after a restart
``verify_stops`` checks every agent holding before stop-status handling resumes. An agent
entry fill (STK/FUT) and a lost stop run the same check (raise only). ``on_fill`` records
each execution once (same order and cumulative quantity), so a backfill can replay them.

Option expiry: agent option holdings (OPT, FOP, SPREAD) within ``expiry_propose_days``
NYSE sessions of expiry get one ``expiry_close`` proposal (deterministic id per
instrument); within ``expiry_force_days`` the close is sent without approval, the one
exception besides protective stops (spec §7). A forced close whose DAY order expired
unfilled is reconciled to ``cancelled`` and forced again by the next sweep.

One exit at a time per instrument: an exit, trim or expiry close is refused ("exit
already in flight") while another agent exit order on the instrument is live or another
exit proposal on it is working (or older and approved/executing); exits are serialized
per instrument so two sent at once cannot both pass or both refuse. A same-id order
(restart, or the forced expiry close's own earlier attempt) is adopted before this check.

IB ending an agent entry or exit order (status Cancelled/ApiCancelled/Inactive) reaches
``on_order_status``: an IB rejection (Inactive, or an IB error code on the order) makes
the proposal ``failed``, any other cancel (the owner in TWS, a DAY order expiring)
``cancelled``; fills are kept, a partly filled entry's stop is sized to its fill, an
unfilled entry's orphan stop is cancelled, and the owner is always told. The agent's own
entry cancels are remembered so their reports are not mistaken for these. At end of day
a working entry with no live order (its status was never seen) is settled the same way.

Notifications go to the owner for failures, fills and cancels; a failing notifier never
breaks a flow.
"""

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import date, datetime, timedelta

from pm_agent.approval.lifecycle import Notifier
from pm_agent.broker.base import (
    Broker,
    ExitAborted,
    FillEvent,
    OpenOrder,
    OrderUpdate,
    StopRole,
    held_units,
    is_agent_ref,
    is_rejection,
    stop_room,
)
from pm_agent.config import Settings
from pm_agent.models import Instrument, Position, Proposal, ProposalState
from pm_agent.risk.limits import option_expiry
from pm_agent.scheduler import sessions_left
from pm_agent.store import Store

log = logging.getLogger(__name__)

_OPTION_KINDS = {"OPT", "FOP", "SPREAD"}
_BRACKET_KINDS = {"STK", "FUT"}  # entries that carry a protective GTC stop
_EXIT_KINDS = {"exit", "trim", "expiry_close"}
_STOP_GONE = {"Cancelled", "ApiCancelled", "Inactive", "Rejected"}
# Expiry close states the force step may take over. The real gate is the agent-held
# quantity (store fills), so a filled or day-expired close is forced again only if the
# agent still holds contracts.
_FORCE_FROM: set[ProposalState] = {"pending", "expired", "rejected", "blocked", "failed",
                                   "cancelled", "filled"}
_MAX_WINDOW_CAL_DAYS = 31  # skip the session count for expiries far outside any window
REARM_MAX = 1
REARM_WINDOW = timedelta(minutes=30)


def expiry_close_id(inst: Instrument) -> str:
    """Deterministic id of the expiry close of an instrument: one per position."""
    return uuid.uuid5(uuid.NAMESPACE_URL,
                      f"pm-agent/expiry_close/{inst.model_dump_json()}").hex


def _proposal_id(order_ref: str) -> str:
    return order_ref.removeprefix("pm-")


def _sessions_left(today: date, expiry: date) -> int:
    """NYSE sessions after ``today`` up to and including ``expiry``."""
    return sessions_left(today, expiry)


_expiry = option_expiry


def _broker_held(inst: Instrument, positions: list[Position]) -> int:
    """Signed units the broker reports (agent + owner). A SPREAD (reported by IB as
    option legs) counts the complete spreads across its legs; mismatched legs count 0."""
    return int(held_units(inst, lambda i: sum(p.qty for p in positions if p.instrument == i)))


def _cap(agent: int, broker: int) -> int:
    """Agent-held units the broker confirms: same sign, smaller magnitude."""
    if agent == 0 or broker == 0 or (agent > 0) != (broker > 0):
        return 0
    return agent if abs(agent) <= abs(broker) else broker


class Executor:
    def __init__(
        self,
        broker: Broker,
        store: Store,
        notifier: Notifier,
        settings: Settings,
        submit: Callable[[Proposal], Awaitable[None]],
        clock: Callable[[], datetime],
    ) -> None:
        self._broker = broker
        self._store = store
        self._notifier = notifier
        self._settings = settings
        self._submit = submit
        self._clock = clock
        self.cancel_timeout_s = 10.0  # eod: wait this long for a parent cancel to land
        self._own_cancels: set[int] = set()  # stop IDs our own flows cancelled
        self._exit_stops: dict[str, tuple[int, float]] = {}  # exit id -> (OCA stop, qty)
        self._stop_px: dict[int, float] = {}  # last seen price of agent stops
        self._rearm_locks: dict[str, asyncio.Lock] = {}
        self._exit_locks: dict[str, asyncio.Lock] = {}  # instrument -> one exit at a time
        self._rearms: dict[str, list[datetime]] = {}  # entry ref -> re-arm attempt times
        self._cancel_lock = asyncio.Lock()  # eod_cancel and /halt never overlap

    # -- helpers -----------------------------------------------------------------------

    async def _notify(self, text: str) -> None:
        try:
            await self._notifier.send(text)
        except Exception:
            log.exception("notification failed")

    def _remember(self, orders: list[OpenOrder]) -> None:
        for o in orders:
            if o.kind == "stop" and is_agent_ref(o.order_ref) and o.price is not None:
                self._stop_px[o.ib_order_id] = o.price

    async def _fail(self, p: Proposal, reason: str) -> None:
        self._store.transition(p.id, {"executing"}, "failed", note=reason)
        await self._notify(f"FAILED {p.kind} {p.side} {p.qty} {p.instrument.symbol} "
                           f"({p.id[:8]}): {reason}")

    def _filled(self, proposal_id: str, kind: str) -> float:
        """Units filled on ``proposal_id``'s orders of role ``kind`` (store fill events;
        per order the highest cum_qty seen, so a re-sent execution never counts twice)."""
        best: dict[int, float] = {}
        for ev in self._store.list_events("fill"):
            if ev.get("id") == proposal_id and ev.get("kind") == kind:
                best[ev["order"]] = max(best.get(ev["order"], 0.0), float(ev["cum_qty"]))
        return sum(best.values())

    def filled_qty(self, proposal_id: str, kind: str) -> float:
        """Units filled on ``proposal_id``'s orders of role ``kind`` (store fill events)."""
        return self._filled(proposal_id, kind)

    def agent_qty(self, inst: Instrument, positions: list[Position]) -> int:
        """Agent-held units of ``inst`` that the broker's ``positions`` confirm."""
        return _cap(self.agent_held(inst), _broker_held(inst, positions))

    def _recorded(self, pid: str, ev: FillEvent) -> bool:
        """This execution is already a fill event (same order and cumulative quantity):
        a re-delivery or a backfill of a fill the live callback already recorded."""
        return any(e.get("id") == pid and e.get("kind") == ev.kind
                   and e.get("order") == ev.ib_order_id
                   and float(e.get("cum_qty", -1)) == float(ev.cum_qty)
                   for e in self._store.list_events("fill"))

    def agent_held(self, inst: Instrument) -> int:
        """Signed units the agent holds in ``inst``, from the store's fill events."""
        props = {p.id: p for p in self._store.list_proposals() if p.instrument == inst}
        best: dict[tuple[str, str, int], float] = {}
        for ev in self._store.list_events("fill"):
            if ev.get("id") in props:
                key = (ev["id"], ev["kind"], ev["order"])
                best[key] = max(best.get(key, 0.0), float(ev["cum_qty"]))
        total = 0.0
        for (pid, kind, _), cum in best.items():
            sign = 1 if props[pid].side == "BUY" else -1
            total += -sign * cum if kind == "stop" else sign * cum  # stop: opposite side
        return int(total)

    def _open_lots(self, inst: Instrument, orders: list[OpenOrder]) -> list[str]:
        """Agent entry proposals holding ``inst``: entries with a fill since the agent's
        holding (store fills, in order) was last flat, plus entries with a live order.
        Exits are not attributed to an entry, so this is how an exited lot drops out."""
        props = {p.id: p for p in self._store.list_proposals() if p.instrument == inst}
        best: dict[tuple[str, str, int], float] = {}
        total = 0.0
        lots: list[str] = []
        for ev in self._store.list_events("fill"):
            p = props.get(ev.get("id"))  # type: ignore[arg-type]
            if p is None:
                continue
            key = (p.id, ev["kind"], ev["order"])
            delta = float(ev["cum_qty"]) - best.get(key, 0.0)
            if delta <= 0:
                continue
            best[key] = float(ev["cum_qty"])
            sign = 1 if p.side == "BUY" else -1
            total += -sign * delta if ev["kind"] == "stop" else sign * delta
            if ev["kind"] == "entry" and p.kind == "entry" and p.id not in lots:
                lots.append(p.id)
            if abs(total) < 1e-9:
                lots.clear()
        for o in orders:
            pid = _proposal_id(o.order_ref)
            if (o.kind == "entry" and o.instrument == inst and is_agent_ref(o.order_ref)
                    and pid not in lots):
                lots.append(pid)
        return lots

    # -- execute -----------------------------------------------------------------------

    async def execute(self, proposal_id: str) -> None:
        """Send an approved proposal's orders. Wired to ``Approvals.on_approved``."""
        p = self._store.get_proposal(proposal_id)
        if p is None:
            return
        if not self._store.transition(p.id, {"approved"}, "executing", note="executing"):
            return
        await self._run(p)

    async def _run(self, p: Proposal) -> None:
        """Place the orders of ``p``, which this call moved into ``executing``."""
        if self._settings.mandate.mode == "dry_run":
            self._store.log_event("dry_run", {"id": p.id, "kind": p.kind, "side": p.side,
                                              "qty": p.qty, "symbol": p.instrument.symbol,
                                              "limit": p.limit_price})
            self._store.transition(p.id, {"executing"}, "cancelled", note="dry_run")
            return
        stops: list[OpenOrder] = []
        try:
            orders = await self._broker.open_orders()
            self._remember(orders)
            mine = [o for o in orders if o.order_ref == p.order_ref]
            if mine:  # placed before a crash/restart: adopt, never send twice
                ids = [o.ib_order_id for o in mine]
                self._store.log_event("order_adopted", {"id": p.id, "orders": ids})
                self._store.transition(p.id, {"executing"}, "working",
                                       note=f"adopted open orders {ids}")
                return
            if p.kind == "entry":
                why = await self._addon(p, orders)
                if why is not None:
                    self._store.log_event("entry_refused", {"id": p.id, "why": why})
                    await self._fail(p, "add-on not supported in v1")
                    return
                ids = await self._broker.place_entry(p)
            elif p.kind in _EXIT_KINDS:
                # One exit at a time per instrument: the next one sees this one working.
                lock = self._exit_locks.setdefault(p.instrument.model_dump_json(),
                                                   asyncio.Lock())
                async with lock:
                    sized = await self._exit_ready(p, await self._broker.open_orders())
                    if isinstance(sized, str):
                        await self._fail(p, sized)
                        return
                    p = sized
                    orders = await self._broker.open_orders()
                    stops = [o for o in orders if o.kind == "stop"
                             and o.instrument == p.instrument and is_agent_ref(o.order_ref)]
                    # The broker cancels these itself before sending the exit.
                    self._own_cancels.update(o.ib_order_id for o in stops)
                    ids = await self._broker.place_exit(p)
                    if len(ids) == 2:
                        self._exit_stops[p.id] = (ids[1], sum(o.qty - o.filled for o in stops))
                        self._stop_px[ids[1]] = stops[0].price
                    self._store.log_event("order_placed", {"id": p.id, "kind": p.kind,
                                                           "orders": ids})
                    self._store.transition(p.id, {"executing"}, "working",
                                           note=f"orders {ids}")
                return
            else:
                raise NotImplementedError(f"{p.kind} proposals are not executed")
        except ExitAborted as e:
            await self._fail(p, e.reason)
            await self._recheck_stops(stops)
            return
        except Exception as e:
            log.exception("execution of %s failed", p.id)
            await self._fail(p, f"{type(e).__name__}: {e}")
            await self._recheck_stops(stops)
            return
        self._store.log_event("order_placed", {"id": p.id, "kind": p.kind, "orders": ids})
        # May already be filled (fill callback during the place await): then not applied.
        self._store.transition(p.id, {"executing"}, "working", note=f"orders {ids}")

    async def _addon(self, p: Proposal, orders: list[OpenOrder]) -> str | None:
        """Why entry ``p`` would be a second agent lot on its instrument, or None."""
        # Either source holding anything blocks: IB lags a fresh fill, and the agent's
        # records stay non-zero when the owner sold its shares by hand.
        records = self.agent_held(p.instrument)
        held = self.agent_qty(p.instrument, await self._broker.positions())
        if records or held:
            return f"agent holds {held} (records {records})"
        for o in orders:
            if (o.kind == "entry" and o.instrument == p.instrument
                    and is_agent_ref(o.order_ref) and o.order_ref != p.order_ref):
                return f"agent entry order {o.ib_order_id} is working"
        for q in self._store.list_proposals({"approved", "executing"}):
            if q.id != p.id and q.kind == "entry" and q.instrument == p.instrument:
                return f"entry {q.id[:8]} is {q.state}"
        return None

    async def _exit_ready(self, p: Proposal, orders: list[OpenOrder]) -> Proposal | str:
        """Before an exit: cancel any working agent entry on the instrument (end-of-day
        path: waits for the cancel, resizes the stop to the final fill), then size the
        exit to what the agent holds. Returns the (re-sized) proposal, or why not to send."""
        inst = p.instrument
        busy = self._exit_in_flight(p, orders)
        if busy is not None:
            self._store.log_event("exit_refused", {"id": p.id, "why": busy})
            return f"exit already in flight on {inst.symbol} ({busy}); not sent"

        def working(os: list[OpenOrder]) -> list[OpenOrder]:
            return [o for o in os if o.kind == "entry" and o.instrument == inst
                    and is_agent_ref(o.order_ref)]

        if working(orders):
            async with self._cancel_lock:
                await self._cancel_entries_locked(await self._broker.open_orders(), "EXIT",
                                                  inst)
            if working(await self._broker.open_orders()):
                return f"working entry on {inst.symbol} could not be cancelled; exit not sent"
        held = self.agent_qty(inst, await self._broker.positions())
        if held == 0:
            return f"no agent holding of {inst.symbol} to exit"
        if p.side != ("SELL" if held > 0 else "BUY"):
            return f"{p.side} does not reduce the agent holding of {held}"
        if p.qty > abs(held):
            self._store.log_event("exit_resized", {"id": p.id, "from": p.qty, "to": abs(held)})
            p = p.model_copy(update={"qty": abs(held)})
            self._store.save_proposal(p)
        return p

    def _exit_in_flight(self, p: Proposal, orders: list[OpenOrder]) -> str | None:
        """Why another agent exit on ``p``'s instrument may still sell, else None: a live
        agent exit order (any proposal but ``p``'s own, which ``_run`` adopts), a working
        exit/trim/expiry close, or an older one approved or executing (it goes first).
        Every exit is sized to the whole agent holding, so a second one could oversell.
        Called under the instrument's exit lock: of two exits sent at once, the second
        sees the first working, so they cannot both refuse each other."""
        for o in orders:
            if (o.kind == "exit" and o.instrument == p.instrument
                    and is_agent_ref(o.order_ref) and o.order_ref != p.order_ref):
                return f"agent exit order {o.ib_order_id} is live"
        for q in self._store.list_proposals({"approved", "executing", "working"}):
            if q.id == p.id or q.kind not in _EXIT_KINDS or q.instrument != p.instrument:
                continue
            if q.state == "working" or q.created_at < p.created_at:
                return f"{q.kind} {q.id[:8]} is {q.state}"
        return None

    async def _recheck_stops(self, stops: list[OpenOrder]) -> None:
        """After a failed exit the old stops may or may not be live: restore the cover if
        some are gone; a live one is no longer ours to cancel, so its later cancel raises
        the alarm."""
        if not stops:
            return
        try:
            live = {o.ib_order_id for o in await self._broker.open_orders()}
        except Exception as e:
            await self._notify(f"UNPROTECTED? could not re-read open orders after an aborted "
                               f"exit ({type(e).__name__}: {e}); check stops for "
                               f"{stops[0].instrument.symbol}")
            return
        gone = [s for s in stops if s.ib_order_id not in live]
        for s in stops:
            if s.ib_order_id in live:
                self._own_cancels.discard(s.ib_order_id)
        if gone:
            await self._cover(gone[0].instrument, "stop gone after aborted exit",
                              price_hint=gone[0].price)

    # -- the stop invariant ------------------------------------------------------------

    async def _cover(self, inst: Instrument, why: str, *, shrink: bool = False,
                     price_hint: float | None = None) -> None:
        """Bring the agent stops on ``inst`` to the one-lot invariant (module docstring).
        Raises cover when short; shrinks it only with ``shrink`` (reconcile), since a
        portfolio lagging a fill must not strip protection. Never raises."""
        lock = self._rearm_locks.setdefault(inst.model_dump_json(), asyncio.Lock())
        async with lock:
            try:
                orders = await self._broker.open_orders()
                positions = await self._broker.positions()
            except Exception as e:
                await self._notify(f"UNPROTECTED? {inst.symbol} stop check failed: could not "
                                   f"read the account ({type(e).__name__}: {e})")
                return
            self._remember(orders)
            try:
                await self._cover_locked(inst, why, orders, positions, shrink, price_hint)
            except Exception as e:
                log.exception("stop check of %s failed", inst.symbol)
                await self._notify(f"UNPROTECTED? {inst.symbol} stop check failed ({why}): "
                                   f"{type(e).__name__}: {e}")

    async def _cover_locked(self, inst: Instrument, why: str, orders: list[OpenOrder],
                            positions: list[Position], shrink: bool,
                            price_hint: float | None) -> None:
        sym = inst.symbol
        raw = self.agent_held(inst)
        signed = _cap(raw, _broker_held(inst, positions))
        need = abs(signed)  # R
        stops = [o for o in orders if o.kind == "stop" and o.instrument == inst
                 and is_agent_ref(o.order_ref)]
        cover = sum(o.qty - o.filled for o in stops)  # S (both sides, for the report)
        lots = self._open_lots(inst, orders)

        async def manual(reason: str) -> None:
            self._store.log_event("stop_check_manual", {"symbol": sym, "why": why,
                                                        "reason": reason, "held": need,
                                                        "records": raw, "cover": cover})
            await self._notify(f"UNPROTECTED/OVER-COVERED {sym} — check manually: {reason}; "
                               f"agent holds {need} (records {raw}), agent stops cover "
                               f"{cover:g} ({why})")

        if len(lots) > 1:
            if cover != need:
                await manual(f"{len(lots)} agent lots")
            return
        lot = self._store.get_proposal(lots[0]) if lots else None
        if lots and lot is None:
            await manual(f"unknown agent entry {lots[0]}")
            return
        if signed:
            side = "SELL" if signed > 0 else "BUY"
        elif lot is not None:
            side = "SELL" if lot.side == "BUY" else "BUY"
        else:
            sides = {o.side for o in stops}
            if not sides:
                return
            if len(sides) > 1:
                await manual("agent stops on both sides")
                return
            side = sides.pop()
        if any(o.side != side for o in stops):
            await manual("agent stops on the opposite side")
            return
        entry = next((o for o in orders if lot is not None and o.kind == "entry"
                      and o.order_ref == lot.order_ref), None)
        unfilled = max(0.0, entry.qty - entry.filled) if entry is not None else 0.0
        gap = stop_room(need, stops, inst, side)  # R - S
        if gap > 0:
            if lot is None:
                await manual("no agent entry for the holding")
                return
            await self._raise_cover(lot, inst, stops, int(gap), entry, need, why, price_hint)
        elif shrink and -gap > unfilled:
            await self._shrink_cover(inst, lot, stops, -gap - unfilled, need, raw, entry,
                                     manual)

    async def _raise_cover(self, lot: Proposal, inst: Instrument, stops: list[OpenOrder],
                           gap: int, entry: OpenOrder | None, need: int, why: str,
                           price_hint: float | None) -> None:
        """S < R: raise the lot's stops (a working entry's never above its size), then
        place a stop for what is left."""
        sym = inst.symbol
        mine = sorted((o for o in stops if o.order_ref == lot.order_ref),
                      key=lambda o: o.qty - o.filled, reverse=True)
        for o in mine:
            if gap <= 0:
                break
            new_total = o.qty + gap
            if entry is not None:  # a working bracket child is tied to its parent's size
                new_total = min(new_total, float(lot.qty))
            if new_total <= o.qty:
                continue
            await self._broker.modify_stop_qty(o.ib_order_id, int(new_total))
            self._store.log_event("stop_resized", {"ref": lot.order_ref, "why": why,
                                                   "order": o.ib_order_id, "from": o.qty,
                                                   "to": int(new_total)})
            await self._notify(f"UNPROTECTED {sym} ({why}: {gap} uncovered) → stop "
                               f"{o.ib_order_id} resized to {int(new_total)}")
            gap -= int(new_total - o.qty)
        if gap <= 0:
            return
        live_px = next((o.price for o in stops if o.price is not None), None)
        price = live_px if live_px is not None else (price_hint if price_hint is not None
                                                     else lot.stop_price)
        await self._place(lot, inst, gap, price, need, "stop2" if mine else "stop", why)

    async def _place(self, lot: Proposal, inst: Instrument, qty: int, price: float | None,
                     need: int, role: StopRole, why: str) -> None:
        sym, ref = inst.symbol, lot.order_ref
        if price is None:
            await self._notify(f"UNPROTECTED {sym} ({why}) — re-arm failed: "
                               "no stop price known")
            return
        now = self._clock()
        recent = [t for t in self._rearms.get(ref, []) if now - t < REARM_WINDOW]
        if len(recent) >= REARM_MAX:
            self._store.log_event("stop_rearm_capped", {"ref": ref, "why": why,
                                                        "attempts": len(recent)})
            await self._notify(f"UNPROTECTED {sym} — re-arm rejected, manual action "
                               f"required ({why}; {len(recent)} re-arm(s) already in the "
                               f"last {int(REARM_WINDOW.total_seconds() // 60)} min)")
            return
        self._rearms[ref] = [*recent, now]
        try:
            new_id = await self._broker.place_stop(ref, inst, qty, price, agent_qty=need,
                                                   role=role)
        except Exception as e:
            log.exception("re-arm of %s failed", ref)
            self._store.log_event("stop_rearm_failed", {
                "ref": ref, "why": why, "error": f"{type(e).__name__}: {e}"})
            await self._notify(f"UNPROTECTED {sym} ({why}) — re-arm failed: "
                               f"{type(e).__name__}: {e}")
            return
        self._stop_px[new_id] = price
        self._store.log_event("stop_rearmed", {"ref": ref, "why": why, "qty": qty,
                                               "price": price, "order": new_id, "role": role})
        await self._notify(f"UNPROTECTED {sym} ({why}) → re-armed stop "
                           f"{qty} @ {price:g} (order {new_id})")

    async def _shrink_cover(self, inst: Instrument, lot: Proposal | None,
                            stops: list[OpenOrder], excess: float, need: int, raw: int,
                            entry: OpenOrder | None,
                            manual: Callable[[str], Awaitable[None]]) -> None:
        """S above what the lot can need: shrink, largest first. A stop is cancelled only
        when R is 0 and the agent's records hold nothing; a working entry's stop is never
        cancelled nor shrunk below that entry's fill."""
        sym = inst.symbol
        if need == 0 and raw != 0:  # records say held, IB shows none: maybe not synced
            await manual("IB confirms no agent holding")
            return
        child_ref = lot.order_ref if lot is not None and entry is not None else None
        entry_filled = (max(entry.filled, self._filled(lot.id, "entry"))
                        if child_ref and lot is not None and entry is not None else 0.0)
        for o in sorted(stops, key=lambda o: o.qty - o.filled, reverse=True):
            if excess <= 0:
                break
            rem = o.qty - o.filled
            floor = 0.0 if need == 0 else 1.0
            if o.order_ref == child_ref:
                floor = max(1.0, entry_filled - o.filled)
            cut = min(excess, rem - floor)
            if cut <= 0:
                continue
            cancel = cut >= rem
            try:
                if cancel:
                    await self._broker.cancel(o.ib_order_id)
                    self._own_cancels.add(o.ib_order_id)  # only once the cancel went out
                    done = f"cancelled ({rem:g} not needed)"
                else:
                    await self._broker.modify_stop_qty(o.ib_order_id, int(o.qty - cut))
                    done = f"resized {o.qty:g} → {int(o.qty - cut)}"
            except Exception as e:
                await self._notify(f"OVER-PROTECTED {sym}: could not shrink stop "
                                   f"{o.ib_order_id} ({type(e).__name__}: {e}); check manually")
                return
            excess -= cut
            self._store.log_event("stop_resized", {
                "ref": o.order_ref, "order": o.ib_order_id, "from": o.qty,
                "to": 0 if cancel else int(o.qty - cut), "cancelled": cancel,
                "why": "over agent holding at reconcile"})
            await self._notify(f"OVER-PROTECTED {sym}: stop {o.ib_order_id} {done}; "
                               f"agent holds {need}")
        if excess > 0:
            await manual(f"{excess:g} more covered than held, cannot shrink further")

    # -- broker callbacks --------------------------------------------------------------

    async def on_fill(self, ev: FillEvent, *, check_stop: bool = True) -> None:
        """Record an agent fill (once per execution) and update its proposal. An entry
        fill of a STK/FUT entry also checks that a live agent stop protects it and
        re-arms it if not (owner-cancelled bracket stop, fill landing after a cancel).
        Backfill passes ``check_stop=False`` and runs ``verify_stops`` once afterwards."""
        if not is_agent_ref(ev.order_ref):
            return  # the owner's manual order
        pid = _proposal_id(ev.order_ref)
        if self._recorded(pid, ev):
            return
        self._store.log_event("fill", {"id": pid, "kind": ev.kind, "order": ev.ib_order_id,
                                       "qty": ev.qty, "cum_qty": ev.cum_qty,
                                       "price": ev.price, "ts": ev.ts})
        p = self._store.get_proposal(pid)
        if p is None:
            await self._notify(f"FILL on unknown agent order {ev.order_ref}: "
                               f"{ev.qty:g} @ {ev.price:g}")
            return
        sym = p.instrument.symbol
        oca = self._exit_stops.get(p.id)  # (stop sent with this exit, qty it covered)
        if ev.kind == "stop":  # the entry's protective stop: stopped out
            await self._notify(f"STOP filled {sym}: {ev.qty:g} @ {ev.price:g} "
                               f"({ev.cum_qty:g} so far)")
            return
        if ev.cum_qty >= p.qty:
            self._store.transition(p.id, {"executing", "working"}, "filled",
                                   note=f"filled {ev.cum_qty:g} @ {ev.price:g}")
            if ev.kind == "exit" and p.id in self._exit_stops:
                stop_id, stop_qty = self._exit_stops.pop(p.id)
                if ev.cum_qty >= stop_qty:  # OCA reduces the stop to zero: IB cancels it
                    self._own_cancels.add(stop_id)
        await self._notify(f"FILL {p.kind} {p.side} {ev.qty:g} {sym} @ {ev.price:g} "
                           f"({ev.cum_qty:g}/{p.qty})")
        if (check_stop and ev.kind == "entry" and p.kind == "entry"
                and p.instrument.kind in _BRACKET_KINDS and p.stop_price is not None):
            await self._check_entry_stop(p)
        if check_stop and p.kind == "trim" and ev.kind == "exit":
            # IB may shrink the OCA stop by more than the trim sold: cover what is left.
            await self._cover(p.instrument, "trim fill left the holding uncovered",
                              price_hint=self._stop_px.get(oca[0]) if oca else None)

    async def _check_entry_stop(self, p: Proposal) -> None:
        """The holding must be covered after an entry fill: raise or re-arm if short."""
        await self._cover(p.instrument, "entry fill not covered by a live stop",
                          price_hint=p.stop_price)

    async def verify_stops(self) -> None:
        """Every agent STK/FUT instrument meets the stop invariant, shrinking included
        (startup/reconnect check: the in-memory record of our own cancels is lost on
        restart, so this runs before stop-status handling is enabled)."""
        insts: list[Instrument] = []
        for p in self._store.list_proposals():
            if (p.kind == "entry" and p.instrument.kind in _BRACKET_KINDS
                    and p.stop_price is not None and p.instrument not in insts):
                insts.append(p.instrument)
        for inst in insts:
            await self._cover(inst, "no live stop at reconcile", shrink=True)

    async def on_order_status(self, u: OrderUpdate) -> None:
        if u.status not in _STOP_GONE or not is_agent_ref(u.order_ref):
            return
        if u.ib_order_id in self._own_cancels:
            return
        if u.kind != "stop":
            try:
                await self._order_ended(u)
            except Exception as e:  # a status callback never raises
                log.exception("handling %s of order %s failed", u.status, u.ib_order_id)
                await self._notify(f"Agent {u.kind} order {u.ib_order_id} ({u.order_ref}) "
                                   f"{u.status} at IB; handling it failed "
                                   f"({type(e).__name__}: {e}). Check it in TWS.")
            return
        entry = self._store.get_proposal(_proposal_id(u.order_ref))
        self._store.log_event("stop_lost", {"ref": u.order_ref, "order": u.ib_order_id,
                                            "status": u.status})
        if entry is None:
            await self._notify(f"UNPROTECTED? agent stop {u.ib_order_id} ({u.order_ref}) "
                               f"{u.status}, but its entry proposal is unknown")
            return
        price = self._stop_px.get(u.ib_order_id, entry.stop_price)
        await self._cover(entry.instrument, f"stop {u.ib_order_id} {u.status}",
                          price_hint=price)

    async def _order_ended(self, u: OrderUpdate) -> None:
        """An agent entry or exit order ended at IB without filling in full: rejected
        (Inactive, or an IB error: ``failed``) or cancelled outside the agent (the owner
        in TWS, a DAY order expiring: ``cancelled``). Fills are kept; a partly filled
        entry's stop is sized to the fill, an unfilled one's orphan stop is cancelled.
        Always told to the owner (spec §7). The agent's own cancels never get here."""
        p = self._store.get_proposal(_proposal_id(u.order_ref))
        if p is None:
            await self._notify(f"Agent {u.kind} order {u.ib_order_id} ({u.order_ref}) "
                               f"{u.status} at IB, but its proposal is unknown")
            return
        role = "entry" if p.kind == "entry" else "exit"
        if role != u.kind:
            return
        done = int(max(u.filled, self._filled(p.id, role)))
        if done >= p.qty:
            self._store.transition(p.id, {"executing", "working"}, "filled",
                                   note=f"filled ({u.status} reported after the fill)")
            return
        rejected = is_rejection(u)
        why = u.status + (f": {u.reason}" if u.reason else "")
        word = "rejected" if rejected else "cancelled"
        if not self._store.transition(p.id, {"executing", "working"},
                                      "failed" if rejected else "cancelled",
                                      note=f"{word} at IB ({why}); {done}/{p.qty} filled"):
            return
        self._store.log_event("order_ended", {"id": p.id, "order": u.ib_order_id,
                                              "status": u.status, "error_code": u.error_code,
                                              "reason": u.reason, "filled": done})
        sym = p.instrument.symbol
        head = (f"{'REJECTED by IB' if rejected else 'CANCELLED at IB'}: {p.kind} {p.side} "
                f"{p.qty} {sym} ({p.id[:8]}) — {why}. {done}/{p.qty} filled")
        if role == "exit":
            self._exit_stops.pop(p.id, None)
            # IB also cancels the exit when its OCA stop fills: say what is left.
            held = self.agent_held(p.instrument)
            left = (f"the agent still holds {abs(held)} and its stop stays live. Nothing "
                    "more will be sold for it: re-propose or close by hand" if held else
                    "the agent's records show nothing left to sell (stopped out?)")
            await self._notify(f"{head}; {left}.")
            return
        try:
            stops = [o for o in await self._broker.open_orders()
                     if o.kind == "stop" and o.order_ref == p.order_ref]
            tail = await self._settle_entry(p, done, stops, word)
        except Exception as e:
            log.exception("settling %s after %s failed", p.id, u.status)
            tail = (f"; checking its stop FAILED ({type(e).__name__}: {e}), check "
                    f"{sym} in TWS")
        await self._notify(f"{head}; nothing more will be bought{tail}.")

    async def _settle_entry(self, p: Proposal, final: int, stops: list[OpenOrder],
                            tag: str) -> str:
        """An entry whose order is gone with ``final`` units filled: cancel its orphan
        stops at zero fill, else size its stop to ``final`` (re-armed if gone). Returns
        a note for the owner's message."""
        if final == 0:
            self._own_cancels.update(s.ib_order_id for s in stops)
            for s in stops:  # IB normally cancels the bracket child with its parent
                with contextlib.suppress(LookupError):
                    await self._broker.cancel(s.ib_order_id)
            return ""
        protected = p.instrument.kind in _BRACKET_KINDS and p.stop_price is not None
        if stops:
            stop = stops[0]
            price = stop.price if stop.price is not None else p.stop_price
            live = {o.ib_order_id for o in await self._broker.open_orders()}
            try:
                if stop.ib_order_id not in live:
                    raise LookupError(f"stop {stop.ib_order_id} gone")
                await self._broker.modify_stop_qty(stop.ib_order_id, final)
            except LookupError:
                await self._cover(p.instrument, f"{tag}: stop gone after partial fill",
                                  price_hint=price)
        elif protected:
            await self._cover(p.instrument, f"{tag}: no stop after partial fill",
                              price_hint=p.stop_price)
        return f", stop sized to {final}" if stops or protected else ""

    # -- end of day --------------------------------------------------------------------

    async def eod_cancel(self) -> None:
        """Cancel working entries (no carry-over, spec §7). A partly filled entry keeps
        its stop, resized to the final filled quantity (re-armed if it is gone). Also
        reconciles working exits whose DAY order is gone."""
        try:
            await self._cancel_entries("EOD")
        except Exception as e:
            await self._notify(f"EOD cancel failed: could not read open orders "
                               f"({type(e).__name__}: {e})")
            return
        # Fresh read: the entry cancels above can take seconds, and an exit placed
        # meanwhile must not be mistaken for an expired one.
        try:
            orders = await self._broker.open_orders()
        except Exception as e:
            await self._notify(f"EOD exit reconcile skipped: could not read open orders "
                               f"({type(e).__name__}: {e})")
            return
        await self._reconcile_entries(orders)
        await self._reconcile_exits(orders)

    async def cancel_working_entries(self, label: str = "HALT") -> int:
        """Cancel every working entry order now (owner ``/halt``) with the end-of-day
        logic: a partly filled entry keeps its stop, resized to the filled quantity.
        Stops of held positions and exits are untouched. Returns the entries handled."""
        return await self._cancel_entries(label)

    async def _cancel_entries(self, label: str) -> int:
        """Raises only if the open orders cannot be read."""
        async with self._cancel_lock:
            # Read inside the lock: a concurrent sweep may have cancelled some already.
            orders = await self._broker.open_orders()
            return await self._cancel_entries_locked(orders, label)

    async def _cancel_entries_locked(self, orders: list[OpenOrder], label: str,
                                     inst: Instrument | None = None) -> int:
        self._remember(orders)
        n = 0
        for p in self._store.list_proposals({"working"}):
            if p.kind != "entry" or (inst is not None and p.instrument != inst):
                continue
            mine = [o for o in orders if o.order_ref == p.order_ref]
            entry = next((o for o in mine if o.kind == "entry"), None)
            if entry is None:
                continue  # fully filled, or gone already
            n += 1
            try:
                await self._eod_one(p, entry, [o for o in mine if o.kind == "stop"], label)
            except Exception as e:
                log.exception("%s cancel of %s failed", label, p.id)
                await self._notify(f"{label} cancel FAILED for {p.instrument.symbol} "
                                   f"({p.id[:8]}): {type(e).__name__}: {e}")
        return n

    async def _await_gone(self, ib_order_id: int) -> bool:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.cancel_timeout_s
        while True:
            if all(o.ib_order_id != ib_order_id for o in await self._broker.open_orders()):
                return True
            if loop.time() >= deadline:
                return False
            await asyncio.sleep(0.1)

    async def _eod_one(self, p: Proposal, entry: OpenOrder, stops: list[OpenOrder],
                       label: str = "EOD") -> None:
        sym = p.instrument.symbol
        tag = label.lower()
        self._store.log_event("eod_cancel", {"id": p.id, "order": entry.ib_order_id,
                                             "filled_before": entry.filled, "qty": p.qty,
                                             "label": label})
        # Our own cancel: its status report must not read as an outside cancel (I1).
        self._own_cancels.add(entry.ib_order_id)
        try:
            await self._broker.cancel(entry.ib_order_id)
        except BaseException:
            self._own_cancels.discard(entry.ib_order_id)
            raise
        # A fill can land while the cancel is in flight: decide on the final quantity only.
        if not await self._await_gone(entry.ib_order_id):
            await self._notify(f"{label} cancel of {sym} entry {entry.ib_order_id} not confirmed "
                               f"within {self.cancel_timeout_s:g}s; its stop was left as is "
                               f"({p.id[:8]})")
            return
        final = int(max(entry.filled, self._filled(p.id, "entry")))
        self._store.log_event("eod_cancel_done", {"id": p.id, "filled": final})
        if final >= p.qty:
            self._store.transition(p.id, {"working"}, "filled",
                                   note=f"filled while {tag} cancel was in flight")
            return
        if final == 0:
            await self._settle_entry(p, 0, stops, tag)
            if self._store.transition(p.id, {"working"}, "cancelled", note=f"{tag} unfilled"):
                await self._notify(f"{label}: cancelled unfilled {p.side} {p.qty} {sym} "
                                   f"({p.id[:8]})")
            return
        tail = await self._settle_entry(p, final, stops, tag)
        if self._store.transition(p.id, {"working"}, "cancelled",
                                  note=f"partial {final}/{p.qty}"):
            await self._notify(f"{label}: cancelled the rest of {p.side} {p.qty} {sym} "
                               f"({p.id[:8]}); {final} filled{tail}")

    async def _reconcile_entries(self, orders: list[OpenOrder]) -> None:
        """Working entries with no live entry order at end of day: IB dropped the order
        without a status reaching the agent (a rejection during an outage, or an eod
        cancel confirmed late). Filled per the store ⇒ filled; partly ⇒ cancelled, its
        stop sized to the fill; nothing filled ⇒ failed. Told to the owner."""
        live = {o.order_ref for o in orders if o.kind == "entry"}
        for p in self._store.list_proposals({"working"}):
            if p.kind != "entry" or p.order_ref in live:
                continue
            done = int(self._filled(p.id, "entry"))
            if done >= p.qty:
                self._store.transition(p.id, {"working"}, "filled", note="filled (reconciled)")
                continue
            to: ProposalState = "cancelled" if done else "failed"
            if not self._store.transition(p.id, {"working"}, to,
                                          note=f"no live order at EOD; {done}/{p.qty} filled"):
                continue
            try:
                stops = [o for o in orders if o.kind == "stop" and o.order_ref == p.order_ref]
                tail = await self._settle_entry(p, done, stops, "eod")
            except Exception as e:
                log.exception("eod settle of %s failed", p.id)
                tail = f"; sizing its stop FAILED ({type(e).__name__}: {e}), check it"
            await self._notify(f"EOD: entry {p.side} {p.qty} {p.instrument.symbol} "
                               f"({p.id[:8]}) has no live order at IB; {done}/{p.qty} filled, "
                               f"recorded as {to}{tail}")

    async def _reconcile_exits(self, orders: list[OpenOrder]) -> None:
        """Working exit/trim/expiry_close proposals with no live order: the DAY order
        expired (or filled unseen). Filled per the store ⇒ filled, else cancelled."""
        live = {o.order_ref for o in orders}
        for p in self._store.list_proposals({"working"}):
            if p.kind not in _EXIT_KINDS or p.order_ref in live:
                continue
            done = self._filled(p.id, "exit")
            if done >= p.qty:
                self._store.transition(p.id, {"working"}, "filled", note="filled (reconciled)")
                continue
            if (self._store.transition(p.id, {"working"}, "cancelled",
                                       note=f"day expired ({done:g}/{p.qty} filled)")
                    and p.kind == "expiry_close"):
                await self._notify(f"Expiry close of {p.instrument.symbol} did not fill "
                                   f"({done:g}/{p.qty}); the DAY order expired. The next "
                                   f"expiry sweep will close it again ({p.id[:8]})")

    # -- option expiry -----------------------------------------------------------------

    async def expiry_sweep(self, today: date) -> None:
        m = self._settings.mandate
        try:
            positions = await self._broker.positions()
            orders = await self._broker.open_orders()
        except Exception as e:
            await self._notify(f"Expiry sweep failed: could not read the account "
                               f"({type(e).__name__}: {e})")
            return
        await self._reconcile_exits(orders)
        entries: dict[Instrument, Proposal] = {}  # latest agent option entry per instrument
        for e in self._store.list_proposals():
            if e.kind == "entry" and e.instrument.kind in _OPTION_KINDS:
                entries[e.instrument] = e
        for inst, e in entries.items():
            expiry = _expiry(inst)
            if expiry is None or (expiry - today).days > _MAX_WINDOW_CAL_DAYS:
                continue
            days = _sessions_left(today, expiry)
            if days > m.expiry_propose_days:
                continue
            held = _cap(self.agent_held(inst), _broker_held(inst, positions))
            if held == 0:
                continue  # no agent holding (the owner's manual contracts are not ours)
            side = "SELL" if held > 0 else "BUY"
            try:
                if days <= m.expiry_force_days:
                    await self._force_close(e, side, abs(held), expiry, days)
                elif self._store.get_proposal(expiry_close_id(inst)) is None:
                    await self._propose_close(e, side, abs(held))
            except Exception as exc:
                log.exception("expiry handling of %s failed", inst)
                await self._notify(f"Expiry close FAILED for {inst.symbol} expiring {expiry}: "
                                   f"{type(exc).__name__}: {exc}")

    async def _close_price(self, inst: Instrument, side: str, marketable: bool) -> float:
        q = await self._broker.quote(inst)
        touch = q.bid if side == "SELL" else q.ask
        if marketable and touch is not None and touch > 0:
            return round(touch, 2)
        if q.mid is not None:
            return round(q.mid, 2)
        raise LookupError(f"no usable quote for {inst.symbol}")

    def _close_proposal(self, e: Proposal, side: str, qty: int, price: float) -> Proposal:
        return Proposal(id=expiry_close_id(e.instrument), created_at=self._clock(),
                        kind="expiry_close", instrument=e.instrument, side=side,  # type: ignore[arg-type]
                        qty=qty, limit_price=price, stop_price=None, max_loss_usd=0.0,
                        exposure_usd=0.0, memo=None, verdict=None, regime=e.regime)

    async def _propose_close(self, e: Proposal, side: str, qty: int) -> None:
        price = await self._close_price(e.instrument, side, marketable=False)
        p = self._close_proposal(e, side, qty, price)
        if self._store.get_proposal(p.id) is not None:
            return  # created while the quote was awaited
        self._store.log_event("expiry_close_proposed", {"id": p.id, "entry": e.id,
                                                        "qty": qty, "limit": price})
        await self._submit(p)

    async def _force_close(self, e: Proposal, side: str, qty: int, expiry: date,
                           days: int) -> None:
        cid = expiry_close_id(e.instrument)
        pre = self._store.get_proposal(cid)
        if pre is not None and pre.state not in _FORCE_FROM:
            return  # approved, executing or working: a close is in flight
        price = await self._close_price(e.instrument, side, marketable=True)
        # No await from here to the CAS: an approval that landed during the quote await
        # is seen now, and none can land between this check, the save and the CAS.
        existing = self._store.get_proposal(cid)
        if existing is not None and existing.state not in _FORCE_FROM:
            return
        p = self._close_proposal(e, side, qty, price)
        if existing is not None:  # content only; save_proposal keeps the stored state
            p = p.model_copy(update={"created_at": existing.created_at,
                                     "state": existing.state})
        self._store.save_proposal(p)
        from_states: set[ProposalState] = {existing.state} if existing else {"pending"}
        if not self._store.transition(cid, from_states, "executing",
                                      note=f"auto_close_exception: {days} trading day(s) "
                                           "to expiry, not approved"):
            return
        overrides = existing is not None and existing.state == "rejected"
        self._store.log_event("auto_close_exception", {
            "id": cid, "entry": e.id, "symbol": e.instrument.symbol, "expiry": expiry,
            "days_left": days, "side": side, "qty": qty, "limit": price,
            "prior_state": existing.state if existing else None})
        await self._run(p)
        state = self._store.get_proposal(cid).state  # type: ignore[union-attr]
        why = "you rejected the close; overriding" if overrides else "not approved"
        if state == "working":
            await self._notify(f"AUTO-CLOSE {e.instrument.symbol} (expires {expiry}, "
                               f"{days} trading day(s) left, {why}): {side} {qty} "
                               f"@ {price:g} sent ({cid[:8]})")
        elif state == "cancelled":
            await self._notify(f"AUTO-CLOSE {e.instrument.symbol} (expires {expiry}) due, "
                               f"dry_run: nothing sent ({cid[:8]})")
        # failed: _run already notified
