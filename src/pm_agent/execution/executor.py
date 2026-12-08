"""Order execution and safety sweeps (spec §7).

``execute`` sends the orders of an owner-approved proposal; ``eod_cancel`` and
``expiry_sweep`` are the scheduled safety sweeps. Every state change goes through the
store's compare-and-set ``transition``, written before the order call that follows it.

Protective stops: a working agent stop that disappears without the agent having cancelled
it (owner cancel in TWS, IB reject, an aborted exit whose cancel landed late) leaves a
position UNPROTECTED. The executor alerts and re-arms it with ``place_stop``, sized to the
quantity still held and not covered by other agent stops. Stops the agent cancels itself
(eod, the broker's exit flow, the OCA stop of a fully filled exit) are remembered by
order ID so their cancel reports raise no alarm. That memory is in-process only.

Option expiry: agent option positions (OPT, FOP, SPREAD entries the agent opened) within
``expiry_propose_days`` NYSE sessions of expiry get one ``expiry_close`` proposal (a
deterministic id per entry); within ``expiry_force_days`` the close is sent without
approval, the one exception besides protective stops (spec §7). The owner's manual
positions are never closed.

Notifications go to the owner for failures, fills and cancels; a failing notifier never
breaks a flow.
"""

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Awaitable, Callable
from datetime import date, datetime, timedelta

import exchange_calendars as xcals

from pm_agent.approval.lifecycle import Notifier
from pm_agent.broker.base import (
    Broker,
    ExitAborted,
    FillEvent,
    OpenOrder,
    OrderUpdate,
    is_agent_ref,
    parse_order_ref,
)
from pm_agent.config import Settings
from pm_agent.models import Instrument, Position, Proposal, ProposalState
from pm_agent.store import Store

log = logging.getLogger(__name__)

_OPTION_KINDS = {"OPT", "FOP", "SPREAD"}
_BRACKET_KINDS = {"STK", "FUT"}  # entries that carry a protective GTC stop
_EXIT_KINDS = {"exit", "trim", "expiry_close"}
_STOP_GONE = {"Cancelled", "ApiCancelled", "Inactive", "Rejected"}
# Expiry close states the force step may take over: not approved (yet), or a failed try.
_FORCE_FROM: set[ProposalState] = {"pending", "expired", "rejected", "blocked", "failed"}
_MAX_WINDOW_CAL_DAYS = 31  # skip the session count for expiries far outside any window


def expiry_close_id(entry_id: str) -> str:
    """Deterministic id of the expiry close for an entry: at most one per position."""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"pm-agent/expiry_close/{entry_id}").hex


def _proposal_id(order_ref: str) -> str:
    return order_ref.removeprefix("pm-")


def _sessions_left(today: date, expiry: date) -> int:
    """NYSE sessions after ``today`` up to and including ``expiry``."""
    if expiry <= today:
        return 0
    cal = xcals.get_calendar("XNYS")
    return len(cal.sessions_in_range((today + timedelta(days=1)).isoformat(),
                                     expiry.isoformat()))


def _expiry(inst: Instrument) -> date | None:
    if inst.legs:
        return min(leg.expiry for leg in inst.legs)
    return inst.expiry


def _held(inst: Instrument, positions: list[Position]) -> int:
    """Signed units held. A SPREAD (reported by IB as option legs) counts the complete
    spreads present across its legs; incomplete or mismatched legs count 0."""
    if inst.kind != "SPREAD":
        return int(sum(p.qty for p in positions if p.instrument == inst))
    kind = "OPT" if inst.exchange == "SMART" else "FOP"
    units: list[float] = []
    for leg in inst.legs:
        leg_inst = inst.model_copy(update={"kind": kind,
                                           "legs": (leg.model_copy(update={"ratio": 1}),)})
        units.append(sum(p.qty for p in positions if p.instrument == leg_inst) / leg.ratio)
    if not units or not (all(u > 0 for u in units) or all(u < 0 for u in units)):
        return 0
    n = int(min(abs(u) for u in units))
    return n if units[0] > 0 else -n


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
        self._own_cancels: set[int] = set()  # stop IDs our own flows cancelled
        self._exit_stops: dict[str, tuple[int, float]] = {}  # exit id -> (OCA stop, qty)
        self._stop_px: dict[int, float] = {}  # last seen price of agent stops
        self._rearm_locks: dict[str, asyncio.Lock] = {}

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
            mine = [o for o in orders
                    if (parsed := parse_order_ref(o.order_ref)) and parsed[0] == p.order_ref]
            if mine:  # placed before a crash/restart: adopt, never send twice
                ids = [o.ib_order_id for o in mine]
                self._store.log_event("order_adopted", {"id": p.id, "orders": ids})
                self._store.transition(p.id, {"executing"}, "working",
                                       note=f"adopted open orders {ids}")
                return
            if p.kind == "entry":
                ids = await self._broker.place_entry(p)
            elif p.kind in _EXIT_KINDS:
                stops = [o for o in orders if o.kind == "stop" and o.instrument == p.instrument
                         and is_agent_ref(o.order_ref)]
                # The broker cancels these itself before sending the exit.
                self._own_cancels.update(o.ib_order_id for o in stops)
                ids = await self._broker.place_exit(p)
                if len(ids) == 2:
                    self._exit_stops[p.id] = (ids[1], sum(o.qty - o.filled for o in stops))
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

    async def _recheck_stops(self, stops: list[OpenOrder]) -> None:
        """After ExitAborted the old stops may or may not be live: re-arm the gone ones;
        a live one is no longer ours to cancel, so its later cancel raises the alarm."""
        if not stops:
            return
        try:
            live = {o.ib_order_id for o in await self._broker.open_orders()}
        except Exception as e:
            await self._notify(f"UNPROTECTED? could not re-read open orders after an aborted "
                               f"exit ({type(e).__name__}: {e}); check stops for "
                               f"{stops[0].instrument.symbol}")
            return
        for s in stops:
            if s.ib_order_id in live:
                self._own_cancels.discard(s.ib_order_id)
            else:
                await self._rearm(s.order_ref, s.instrument, s.qty - s.filled, s.price,
                                  why="stop gone after aborted exit")

    async def _rearm(self, entry_ref: str, inst: Instrument, qty_hint: float,
                     price: float | None, why: str) -> None:
        lock = self._rearm_locks.setdefault(entry_ref, asyncio.Lock())
        async with lock:
            sym = inst.symbol
            try:
                orders = await self._broker.open_orders()
                if any(o.kind == "stop" and o.order_ref == entry_ref for o in orders):
                    return  # already protected (re-armed by a concurrent path)
                held = sum(p.qty for p in await self._broker.positions() if p.instrument == inst)
                side = "SELL" if held > 0 else "BUY"
                covered = sum(o.qty - o.filled for o in orders
                              if o.kind == "stop" and o.instrument == inst and o.side == side
                              and is_agent_ref(o.order_ref))
                qty = int(min(qty_hint, abs(held) - covered))
            except Exception as e:
                await self._notify(f"UNPROTECTED {sym} ({why}) — re-arm failed: "
                                   f"{type(e).__name__}: {e}")
                return
            if qty <= 0:
                self._store.log_event("stop_not_rearmed", {"ref": entry_ref, "why": why,
                                                           "reason": "nothing held to protect"})
                return
            if price is None:
                await self._notify(f"UNPROTECTED {sym} ({why}) — re-arm failed: "
                                   "no stop price known")
                return
            try:
                new_id = await self._broker.place_stop(entry_ref, inst, qty, price)
            except Exception as e:
                log.exception("re-arm of %s failed", entry_ref)
                self._store.log_event("stop_rearm_failed", {"ref": entry_ref, "why": why,
                                                            "error": f"{type(e).__name__}: {e}"})
                await self._notify(f"UNPROTECTED {sym} ({why}) — re-arm failed: "
                                   f"{type(e).__name__}: {e}")
                return
            self._stop_px[new_id] = price
            self._store.log_event("stop_rearmed", {"ref": entry_ref, "why": why, "qty": qty,
                                                   "price": price, "order": new_id})
            await self._notify(f"UNPROTECTED {sym} ({why}) → re-armed stop "
                               f"{qty} @ {price:g} (order {new_id})")

    # -- broker callbacks --------------------------------------------------------------

    async def on_fill(self, ev: FillEvent) -> None:
        if not is_agent_ref(ev.order_ref):
            return  # the owner's manual order
        pid = _proposal_id(ev.order_ref)
        self._store.log_event("fill", {"id": pid, "kind": ev.kind, "order": ev.ib_order_id,
                                       "qty": ev.qty, "cum_qty": ev.cum_qty,
                                       "price": ev.price, "ts": ev.ts})
        p = self._store.get_proposal(pid)
        if p is None:
            await self._notify(f"FILL on unknown agent order {ev.order_ref}: "
                               f"{ev.qty:g} @ {ev.price:g}")
            return
        sym = p.instrument.symbol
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

    async def on_order_status(self, u: OrderUpdate) -> None:
        if u.kind != "stop" or u.status not in _STOP_GONE or not is_agent_ref(u.order_ref):
            return
        if u.ib_order_id in self._own_cancels:
            return
        entry = self._store.get_proposal(_proposal_id(u.order_ref))
        self._store.log_event("stop_lost", {"ref": u.order_ref, "order": u.ib_order_id,
                                            "status": u.status})
        if entry is None:
            await self._notify(f"UNPROTECTED? agent stop {u.ib_order_id} ({u.order_ref}) "
                               f"{u.status}, but its entry proposal is unknown")
            return
        hint = u.remaining if u.remaining > 0 else entry.qty
        price = self._stop_px.get(u.ib_order_id, entry.stop_price)
        await self._rearm(u.order_ref, entry.instrument, hint, price,
                          why=f"stop {u.ib_order_id} {u.status}")

    # -- end of day --------------------------------------------------------------------

    async def eod_cancel(self) -> None:
        """Cancel working entries (no carry-over, spec §7). A partly filled entry keeps
        its stop, resized to the filled quantity (re-armed if it is gone)."""
        try:
            orders = await self._broker.open_orders()
        except Exception as e:
            await self._notify(f"EOD cancel failed: could not read open orders "
                               f"({type(e).__name__}: {e})")
            return
        self._remember(orders)
        for p in self._store.list_proposals({"working"}):
            if p.kind != "entry":
                continue
            mine = [o for o in orders if o.order_ref == p.order_ref]
            entry = next((o for o in mine if o.kind == "entry"), None)
            if entry is None:
                continue  # fully filled, or gone already
            try:
                await self._eod_one(p, entry, [o for o in mine if o.kind == "stop"])
            except Exception as e:
                log.exception("eod cancel of %s failed", p.id)
                await self._notify(f"EOD cancel FAILED for {p.instrument.symbol} "
                                   f"({p.id[:8]}): {type(e).__name__}: {e}")

    async def _eod_one(self, p: Proposal, entry: OpenOrder, stops: list[OpenOrder]) -> None:
        filled = int(entry.filled)
        sym = p.instrument.symbol
        self._store.log_event("eod_cancel", {"id": p.id, "order": entry.ib_order_id,
                                             "filled": filled, "qty": p.qty})
        if filled == 0:
            self._own_cancels.update(s.ib_order_id for s in stops)
            await self._broker.cancel(entry.ib_order_id)
            for s in stops:  # IB cancels the bracket child with its parent
                with contextlib.suppress(LookupError):
                    await self._broker.cancel(s.ib_order_id)
            note = "eod unfilled"
            text = f"EOD: cancelled unfilled {p.side} {p.qty} {sym} ({p.id[:8]})"
        else:
            await self._broker.cancel(entry.ib_order_id)
            if stops:
                stop = stops[0]
                try:
                    await self._broker.modify_stop_qty(stop.ib_order_id, filled)
                except LookupError:
                    await self._rearm(p.order_ref, p.instrument, filled,
                                      stop.price if stop.price is not None else p.stop_price,
                                      why="eod: stop gone after partial fill")
            elif p.stop_price is not None and p.instrument.kind in _BRACKET_KINDS:
                await self._rearm(p.order_ref, p.instrument, filled, p.stop_price,
                                  why="eod: no stop after partial fill")
            note = f"partial {filled}/{p.qty}"
            text = (f"EOD: cancelled the rest of {p.side} {p.qty} {sym} ({p.id[:8]}); "
                    f"{filled} filled, stop sized to {filled}")
        self._store.transition(p.id, {"working"}, "cancelled", note=note)
        await self._notify(text)

    # -- option expiry -----------------------------------------------------------------

    async def expiry_sweep(self, today: date) -> None:
        m = self._settings.mandate
        try:
            positions = await self._broker.positions()
        except Exception as e:
            await self._notify(f"Expiry sweep failed: could not read positions "
                               f"({type(e).__name__}: {e})")
            return
        used: dict[Instrument, int] = {}
        for e in self._store.list_proposals({"working", "filled", "cancelled"}):
            inst = e.instrument
            if e.kind != "entry" or inst.kind not in _OPTION_KINDS:
                continue
            expiry = _expiry(inst)
            if expiry is None or (expiry - today).days > _MAX_WINDOW_CAL_DAYS:
                continue
            days = _sessions_left(today, expiry)
            if days > m.expiry_propose_days:
                continue
            held = _held(inst, positions)
            free = abs(held) - used.get(inst, 0)
            qty = min(e.qty, free)
            if qty <= 0:
                continue
            used[inst] = used.get(inst, 0) + qty
            side = "SELL" if held > 0 else "BUY"
            try:
                if days <= m.expiry_force_days:
                    await self._force_close(e, side, qty, expiry, days)
                elif self._store.get_proposal(expiry_close_id(e.id)) is None:
                    await self._propose_close(e, side, qty)
            except Exception as exc:
                log.exception("expiry handling of %s failed", e.id)
                await self._notify(f"Expiry close FAILED for {inst.symbol} expiring {expiry} "
                                   f"({e.id[:8]}): {type(exc).__name__}: {exc}")

    async def _close_price(self, inst: Instrument, side: str, marketable: bool) -> float:
        q = await self._broker.quote(inst)
        touch = q.bid if side == "SELL" else q.ask
        if marketable and touch is not None and touch > 0:
            return round(touch, 2)
        if q.mid is not None:
            return round(q.mid, 2)
        raise LookupError(f"no usable quote for {inst.symbol}")

    def _close_proposal(self, e: Proposal, side: str, qty: int, price: float) -> Proposal:
        return Proposal(id=expiry_close_id(e.id), created_at=self._clock(), kind="expiry_close",
                        instrument=e.instrument, side=side, qty=qty, limit_price=price,  # type: ignore[arg-type]
                        stop_price=None, max_loss_usd=0.0, exposure_usd=0.0, memo=None,
                        verdict=None, regime=e.regime)

    async def _propose_close(self, e: Proposal, side: str, qty: int) -> None:
        price = await self._close_price(e.instrument, side, marketable=False)
        p = self._close_proposal(e, side, qty, price)
        self._store.log_event("expiry_close_proposed", {"id": p.id, "entry": e.id,
                                                        "qty": qty, "limit": price})
        await self._submit(p)

    async def _force_close(self, e: Proposal, side: str, qty: int, expiry: date,
                           days: int) -> None:
        cid = expiry_close_id(e.id)
        existing = self._store.get_proposal(cid)
        if existing is not None and existing.state not in _FORCE_FROM:
            return  # approved, in flight, done, or dry-run cancelled
        price = await self._close_price(e.instrument, side, marketable=True)
        p = self._close_proposal(e, side, qty, price)
        if existing is not None:  # content only; save_proposal keeps the stored state
            p = p.model_copy(update={"created_at": existing.created_at,
                                     "state": existing.state})
        self._store.save_proposal(p)
        from_states = _FORCE_FROM if existing is not None else {"pending"}
        if not self._store.transition(cid, from_states, "executing",
                                      note=f"auto_close_exception: {days} trading day(s) "
                                           "to expiry, not approved"):
            return
        self._store.log_event("auto_close_exception", {
            "id": cid, "entry": e.id, "symbol": e.instrument.symbol, "expiry": expiry,
            "days_left": days, "side": side, "qty": qty, "limit": price})
        await self._run(p)
        state = self._store.get_proposal(cid).state  # type: ignore[union-attr]
        if state == "working":
            await self._notify(f"AUTO-CLOSE {e.instrument.symbol} (expires {expiry}, "
                               f"{days} trading day(s) left, not approved): {side} {qty} "
                               f"@ {price:g} sent ({cid[:8]})")
        elif state == "cancelled":
            await self._notify(f"AUTO-CLOSE {e.instrument.symbol} (expires {expiry}) due, "
                               f"dry_run: nothing sent ({cid[:8]})")
        # failed: _run already notified
