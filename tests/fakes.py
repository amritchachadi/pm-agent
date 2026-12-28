"""In-memory test doubles. ``FakeBroker`` implements ``pm_agent.broker.base.Broker``.

Quick reference (used by Tasks 9–12)::

    fb = FakeBroker(account="DU123", nav=10_000.0, mandate=None)
    fb.set_quote(inst, bid=99.9, ask=100.1, last=100.0, ts=None)   # scriptable quotes
    fb.set_liquidity(inst, Liquidity(...)); fb.set_bars("SPY", df)
    fb.set_index_bars("VIX", df)  # bars(sym, days, kind="IND"); unset => empty frame
    fb.add_position(Position(...))          # seed holdings (e.g. the owner's manual ones)
    fb.add_open_order(OpenOrder(...))       # seed working orders (e.g. after a "restart")
    ids = await fb.place_entry(p)           # -> [entry_id] or [entry_id, stop_id]
    await fb.emit_fill(entry_id, qty=6, price=100.0)   # calls on_fill callbacks
    exit_id, stop_id = await fb.place_exit(x)          # stop + exit as an OCA pair (C1)
    fb.stop_cancel_confirms = False         # next protected place_exit -> ExitAborted
    stop_id = await fb.place_stop("pm-abc", inst, 6, 95.0)  # re-arm a stop
    await fb.emit_order_status(entry_id, "Cancelled")  # calls on_order_status callbacks
    await fb.emit_disconnect()              # calls on_disconnect callbacks
    await fb.emit_fill(entry_id, 4, 100.0, deliver=False)  # filled while we were down
    await fb.executions(since)              # every fill so far (IB reqExecutions)

Recorded calls: ``placed_entries`` / ``placed_exits`` (Proposals, successful calls
only), ``placed_stops`` ((entry order_ref, stop id)), ``cancelled`` (order IDs),
``stop_qty_changes`` ((order ID, qty)), ``oca_exits`` ((exit id, stop id, oca group)).
``fail_next_place = Exc(...)`` makes the next place_* call raise it, recording nothing.
``fill_during_cancel[order_id] = (qty, price)`` makes that order fill (emit_fill) inside
its ``cancel`` call before the cancel completes: the IB race at end of day.

Fidelity with IBBroker: cancel/modify_stop_qty refuse non-``pm-`` orders
(PermissionError); place_entry refuses an order_ref that already has an open entry
(RuntimeError); a bracket stop cannot fill before its parent has filled; place_exit without a
working stop refuses a side or qty that does not reduce the held position (SPREADs
counted from their legs); with a working stop it cancels it (or raises ExitAborted if ``stop_cancel_confirms`` is False or
the stop has a fill), then opens a new stop for min(held, agent-stop coverage) plus the
exit in one OCA group: a fill on either reduces the other. Trims raise ExitAborted
unless ``FakeBroker(trims_enabled=True)``. place_stop refuses a qty above
``stop_room(min(agent_qty, held), ...)`` (the definition IBBroker and the executor
share) and a raw ref (``<ref>:stop`` / ``<ref>:stop2``) that is already open;
``raw_ref(order_id)`` gives an order's raw IB ref.
"""

from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, date, datetime

import pandas as pd

from pm_agent.broker.base import (
    BrokerModeError,
    ExitAborted,
    FillEvent,
    OpenOrder,
    OrderUpdate,
    StopRole,
    check_account,
    held_units,
    is_agent_ref,
    stop_order_ref,
    stop_room,
)
from pm_agent.config import Mandate
from pm_agent.models import Instrument, Position, Proposal, Quote
from pm_agent.risk.limits import Liquidity

_STOP_KINDS = {"STK", "FUT"}


class FakeBroker:
    """In-memory Broker. Orders never fill on their own: call ``emit_fill``.

    ``mandate``: if given, ``connect()`` applies the real account check and order calls
    raise ``BrokerModeError`` in dry_run, exactly like IBBroker.
    """

    def __init__(self, account: str = "DU123", nav: float = 10_000.0,
                 mandate: Mandate | None = None, trims_enabled: bool = False) -> None:
        self.trims_enabled = trims_enabled  # mirrors ib.TRIMS_ENABLED (off by default)
        self.account = account
        self.nav = nav
        self.mandate = mandate
        self.connected = False
        self.link_dead = False  # gateway socket up, but its link to IB's servers is gone
        self.link_warning = False  # IB reported the link lost (code 1100)
        self.quotes: dict[Instrument, Quote] = {}
        self.liquidities: dict[Instrument, Liquidity] = {}
        self.bar_frames: dict[str, pd.DataFrame] = {}
        self.index_bar_frames: dict[str, pd.DataFrame] = {}
        self.chains: dict[str, tuple[list[date], list[float]]] = {}  # option_chain
        self.ivs: dict[str, float] = {}  # implied_vol, percent
        self.expiry_strikes: dict[tuple[str, date], list[float]] = {}  # option_strikes
        self._positions: dict[Instrument, Position] = {}
        self._orders: dict[int, OpenOrder] = {}
        self._raw: dict[int, str] = {}  # order id -> raw IB orderRef (role suffix kept)
        self._from_fills: set[Instrument] = set()  # positions whose risk_usd we derive
        self._next_id = 1
        self.placed_entries: list[Proposal] = []
        self.placed_exits: list[Proposal] = []
        self.cancelled: list[int] = []
        self.stop_qty_changes: list[tuple[int, int]] = []
        self.placed_stops: list[tuple[str, int]] = []
        self.oca_exits: list[tuple[int, int, str]] = []
        self.fail_next_place: Exception | None = None
        self.stop_cancel_confirms = True
        # ib order id -> (qty, price): that order fills while its cancel is in flight
        # (IB can execute an order before the cancel lands), then the cancel completes.
        self.fill_during_cancel: dict[int, tuple[float, float]] = {}
        self._oca: dict[int, int] = {}  # order id -> OCA sibling id
        self._parent_of: dict[int, int] = {}  # bracket stop id -> entry id
        self._fill_cbs: list[Callable[[FillEvent], Awaitable[None]]] = []
        self._status_cbs: list[Callable[[OrderUpdate], Awaitable[None]]] = []
        self._disc_cbs: list[Callable[[], Awaitable[None]]] = []
        self.fill_log: list[FillEvent] = []  # every execution, delivered or not

    # --- scripting ---------------------------------------------------------------------

    def set_quote(self, inst: Instrument, bid: float | None, ask: float | None,
                  last: float | None = None, ts: datetime | None = None) -> None:
        self.quotes[inst] = Quote(bid=bid, ask=ask, last=last, ts=ts or datetime.now(UTC))

    def set_liquidity(self, inst: Instrument, liq: Liquidity) -> None:
        self.liquidities[inst] = liq

    def set_bars(self, symbol: str, df: pd.DataFrame) -> None:
        self.bar_frames[symbol] = df

    def set_index_bars(self, symbol: str, df: pd.DataFrame) -> None:
        """Scriptable index bars (``bars(symbol, days, kind="IND")``)."""
        self.index_bar_frames[symbol] = df

    def add_position(self, pos: Position) -> None:
        """Seed a holding; it is returned verbatim (its risk_usd is not recomputed)."""
        self._positions[pos.instrument] = pos
        self._from_fills.discard(pos.instrument)

    def add_open_order(self, order: OpenOrder, raw_ref: str | None = None) -> None:
        self._orders[order.ib_order_id] = order
        self._raw[order.ib_order_id] = raw_ref or self._default_raw(order.order_ref, order.kind)
        self._next_id = max(self._next_id, order.ib_order_id + 1)

    def order(self, ib_order_id: int) -> OpenOrder:
        return self._orders[ib_order_id]

    def raw_ref(self, ib_order_id: int) -> str:
        return self._raw[ib_order_id]

    @staticmethod
    def _default_raw(ref: str, kind: str) -> str:
        return ref if kind == "entry" or not is_agent_ref(ref) else f"{ref}:{kind}"

    # --- Broker: connection & callbacks ------------------------------------------------

    async def connect(self) -> str:
        if self.mandate is not None:
            check_account(self.account, self.mandate)
        self.connected = True
        return self.account

    async def disconnect(self) -> None:
        self.connected = False

    def is_connected(self) -> bool:
        return self.connected

    def link_lost(self) -> bool:
        return self.link_warning

    async def link_ok(self) -> bool:
        return self.connected and not self.link_dead

    def on_disconnect(self, cb: Callable[[], Awaitable[None]]) -> None:
        self._disc_cbs.append(cb)

    def on_fill(self, cb: Callable[[FillEvent], Awaitable[None]]) -> None:
        self._fill_cbs.append(cb)

    def on_order_status(self, cb: Callable[[OrderUpdate], Awaitable[None]]) -> None:
        self._status_cbs.append(cb)

    # --- Broker: reads -----------------------------------------------------------------

    async def nav_usd(self) -> float:
        return self.nav

    async def positions(self) -> list[Position]:
        """Seeded positions verbatim; positions built by fills get risk_usd from the
        working stops like IBBroker (stop distance, else market value)."""
        return [
            pos.model_copy(update={"risk_usd": self._risk(pos)})
            if pos.instrument in self._from_fills else pos
            for pos in self._positions.values()
        ]

    async def open_orders(self) -> list[OpenOrder]:
        return list(self._orders.values())

    async def quote(self, inst: Instrument) -> Quote:
        """Scripted quote, or an empty one (bid/ask None) if none was set."""
        return self.quotes.get(inst) or Quote(bid=None, ask=None, last=None, ts=datetime.now(UTC))

    async def bars(self, symbol: str, days: int, kind: str = "STK") -> pd.DataFrame:
        df = (self.index_bar_frames if kind == "IND" else self.bar_frames).get(symbol)
        if df is None:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"],
                                index=pd.DatetimeIndex([]), dtype=float)
        return df.tail(days)

    async def liquidity(self, inst: Instrument) -> Liquidity:
        return self.liquidities.get(inst, Liquidity(adv=None, spread_pct=None, open_interest=None))

    async def option_chain(self, symbol: str) -> tuple[list[date], list[float]]:
        return self.chains.get(symbol, ([], []))

    async def option_strikes(self, symbol: str, expiry: date) -> list[float]:
        """Per-expiry strikes if scripted, else the chain's union."""
        per = self.expiry_strikes.get((symbol, expiry))
        return per if per is not None else self.chains.get(symbol, ([], []))[1]

    async def implied_vol(self, symbol: str) -> float | None:
        return self.ivs.get(symbol)

    async def executions(self, since: datetime | None) -> list[FillEvent]:
        """Every execution (agent and manual) at or after ``since``, oldest first,
        whether or not it was delivered to on_fill (like IB's reqExecutions)."""
        return [ev for ev in self.fill_log if since is None or ev.ts >= since]

    # --- Broker: orders ----------------------------------------------------------------

    def _guard(self) -> None:
        if self.mandate is not None and self.mandate.mode == "dry_run":
            raise BrokerModeError("order call in dry_run")
        if self.fail_next_place is not None:
            exc, self.fail_next_place = self.fail_next_place, None
            raise exc

    def _new_order(self, ref: str, inst: Instrument, side: str, qty: float,
                   kind: str, price: float | None, raw: str | None = None) -> int:
        oid = self._next_id
        self._next_id += 1
        self._raw[oid] = raw or self._default_raw(ref, kind)
        self._orders[oid] = OpenOrder(order_ref=ref, ib_order_id=oid, instrument=inst,
                                      side=side, qty=float(qty), filled=0.0, kind=kind,  # type: ignore[arg-type]
                                      price=price)
        return oid

    def _open(self, order_ref: str, kind: str) -> list[OpenOrder]:
        return [o for o in self._orders.values() if o.order_ref == order_ref and o.kind == kind]

    def _held(self, inst: Instrument) -> float:
        pos = self._positions.get(inst)
        return pos.qty if pos else 0.0

    async def place_entry(self, p: Proposal) -> list[int]:
        self._guard()
        if self._open(p.order_ref, "entry"):
            raise RuntimeError(f"an open order with ref {p.order_ref} already exists")
        self.placed_entries.append(p)
        ids = [self._new_order(p.order_ref, p.instrument, p.side, p.qty, "entry", p.limit_price)]
        if p.stop_price is not None and p.instrument.kind in _STOP_KINDS:
            stop_side = "SELL" if p.side == "BUY" else "BUY"
            ids.append(self._new_order(p.order_ref, p.instrument, stop_side, p.qty, "stop",
                                       p.stop_price))
            self._parent_of[ids[1]] = ids[0]
        return ids

    async def place_exit(self, p: Proposal) -> list[int]:
        """[exit_id] without a working stop; else [exit_id, new_stop_id] (OCA pair).
        The new stop covers min(held, what the cancelled agent stops covered)."""
        self._guard()
        if p.kind == "trim" and not self.trims_enabled:
            raise ExitAborted("trims disabled until OCA reduce semantics are verified on paper")
        if self._open(p.order_ref, "exit"):
            raise RuntimeError(f"an open exit with ref {p.order_ref} already exists")
        stops = [o for o in self._orders.values()
                 if o.kind == "stop" and o.instrument == p.instrument and is_agent_ref(o.order_ref)]
        if not stops:
            held = held_units(p.instrument, self._held)
            if held == 0 or p.side != ("SELL" if held > 0 else "BUY") or p.qty > abs(held):
                raise ExitAborted(f"{p.side} {p.qty} does not reduce the {held:g} held in "
                                  f"{p.instrument.symbol}; exit not sent")
            self.placed_exits.append(p)
            return [self._new_order(p.order_ref, p.instrument, p.side, p.qty, "exit", p.limit_price)]
        if any(o.filled > 0 for o in stops):
            raise ExitAborted("working stop already has fills; exit not sent")
        if len({o.price for o in stops}) != 1:
            raise ExitAborted("working stops disagree on price")
        held = self._held(p.instrument)
        covered = min(abs(held), sum(o.qty - o.filled for o in stops))
        reduce_side = "SELL" if held > 0 else "BUY"
        if held == 0 or p.side != reduce_side or p.qty > covered:
            raise ExitAborted(f"{p.side} {p.qty} does not reduce agent-covered qty {covered:g}")
        if not self.stop_cancel_confirms:
            raise ExitAborted("cancel of stop not confirmed; exit not sent")
        for o in stops:
            await self.cancel(o.ib_order_id)
        self.placed_exits.append(p)
        stop_id = self._new_order(stops[0].order_ref, p.instrument, reduce_side, covered,
                                  "stop", stops[0].price)
        exit_id = self._new_order(p.order_ref, p.instrument, p.side, p.qty, "exit", p.limit_price)
        self._oca[stop_id], self._oca[exit_id] = exit_id, stop_id
        self.oca_exits.append((exit_id, stop_id, f"oca-{p.id}"))
        return [exit_id, stop_id]

    async def place_stop(self, entry_order_ref: str, instrument: Instrument, qty: int,
                         stop_price: float, *, agent_qty: int | None = None,
                         role: StopRole = "stop") -> int:
        self._guard()
        if not is_agent_ref(entry_order_ref) or ":" in entry_order_ref:
            raise ValueError(f"{entry_order_ref!r} is not an agent entry order_ref")
        if instrument.kind not in {"STK", "FUT", "FOP"}:
            raise ValueError(f"no broker stops for {instrument.kind}")
        raw = stop_order_ref(entry_order_ref, role)
        if any(self._raw.get(oid) == raw for oid in self._orders):
            raise RuntimeError(f"an open order with ref {raw} already exists")
        held = self._held(instrument)
        if held == 0:
            raise LookupError(f"no {instrument.symbol} position to protect")
        side = "SELL" if held > 0 else "BUY"
        cap = abs(held) if agent_qty is None else min(abs(agent_qty), abs(held))
        room = stop_room(cap, self._orders.values(), instrument, side)
        if qty > room:
            raise ValueError(f"stop qty {qty} exceeds uncovered agent qty {max(room, 0):g}")
        oid = self._new_order(entry_order_ref, instrument, side, qty, "stop", stop_price, raw)
        self.placed_stops.append((entry_order_ref, oid))
        return oid

    async def cancel(self, ib_order_id: int) -> None:
        if ib_order_id not in self._orders:
            raise LookupError(f"no open order {ib_order_id}")
        if not is_agent_ref(self._orders[ib_order_id].order_ref):
            raise PermissionError(f"order {ib_order_id} is the owner's manual order; not touched")
        race = self.fill_during_cancel.pop(ib_order_id, None)
        if race is not None:
            await self.emit_fill(ib_order_id, qty=race[0], price=race[1])
        self.cancelled.append(ib_order_id)
        self._orders.pop(ib_order_id, None)  # gone already if the racing fill completed it

    async def modify_stop_qty(self, ib_order_id: int, qty: int) -> None:
        if self.mandate is not None and self.mandate.mode == "dry_run":
            raise BrokerModeError("modify_stop_qty in dry_run")
        if qty <= 0:
            raise ValueError("stop qty must be positive; cancel the stop instead")
        o = self._orders[ib_order_id]
        if o.kind != "stop" or not is_agent_ref(o.order_ref):
            raise PermissionError(f"order {ib_order_id} is not an agent stop")
        self.stop_qty_changes.append((ib_order_id, qty))
        self._orders[ib_order_id] = replace(o, qty=float(qty))

    # --- event emitters ----------------------------------------------------------------

    async def emit_fill(self, ib_order_id: int, qty: float, price: float,
                        ts: datetime | None = None, update_positions: bool = True,
                        deliver: bool = True) -> FillEvent:
        """Fill ``qty`` of an open order at ``price``: updates the order (removed when
        complete), its OCA sibling (reduced by ``qty``), the position (unless
        ``update_positions=False``), records it for ``executions`` and calls on_fill
        (unless ``deliver=False``: the fill happened while the agent was disconnected).
        A bracket stop cannot fill while its parent entry is open and unfilled
        (RuntimeError)."""
        o = self._orders[ib_order_id]
        parent = self._orders.get(self._parent_of.get(ib_order_id, -1))
        if parent is not None and parent.filled == 0:
            raise RuntimeError(f"stop {ib_order_id} cannot fill before its parent entry fills")
        sib_id = self._oca.pop(ib_order_id, None)
        if sib_id is not None and sib_id in self._orders:
            sib = self._orders[sib_id]
            if sib.qty - qty <= sib.filled:
                del self._orders[sib_id]
                self._oca.pop(sib_id, None)
            else:
                self._orders[sib_id] = replace(sib, qty=sib.qty - qty)
                self._oca[ib_order_id] = sib_id
        cum = o.filled + qty
        if cum >= o.qty:
            del self._orders[ib_order_id]
        else:
            self._orders[ib_order_id] = replace(o, filled=cum)
        if update_positions:
            self._apply_fill(o.instrument, qty if o.side == "BUY" else -qty, price)
        ev = FillEvent(order_ref=o.order_ref, ib_order_id=ib_order_id, qty=float(qty),
                       cum_qty=float(cum), price=price, ts=ts or datetime.now(UTC), kind=o.kind)
        self.fill_log.append(ev)
        if deliver:
            for cb in self._fill_cbs:
                await cb(ev)
        return ev

    async def emit_order_status(self, ib_order_id: int, status: str, *, reason: str = "",
                                error_code: int = 0) -> OrderUpdate:
        """Status change for an order; terminal statuses (Cancelled, ApiCancelled,
        Inactive, Rejected, Filled) remove it. ``reason`` / ``error_code``: IB's error
        for the order (a rejection), as ``IBBroker`` reads it from the trade log."""
        o = self._orders[ib_order_id]
        if status in ("Cancelled", "ApiCancelled", "Inactive", "Rejected", "Filled"):
            del self._orders[ib_order_id]
        up = OrderUpdate(order_ref=o.order_ref, ib_order_id=ib_order_id, status=status,
                         filled=o.filled, remaining=o.qty - o.filled,
                         avg_fill_price=0.0, kind=o.kind, error_code=error_code,
                         reason=reason)
        for cb in self._status_cbs:
            await cb(up)
        return up

    async def emit_disconnect(self) -> None:
        self.connected = False
        for cb in self._disc_cbs:
            await cb()

    # --- internals ---------------------------------------------------------------------

    def _apply_fill(self, inst: Instrument, signed_qty: float, price: float) -> None:
        old = self._positions.get(inst)
        q0 = old.qty if old else 0.0
        q1 = q0 + signed_qty
        if q1 == 0:
            self._positions.pop(inst, None)
            self._from_fills.discard(inst)
            return
        self._from_fills.add(inst)
        avg = price if not old or (q0 > 0) != (q1 > 0) else (
            old.avg_cost if abs(q1) < abs(q0) else (old.avg_cost * q0 + price * signed_qty) / q1
        )
        mv = q1 * price * inst.multiplier
        self._positions[inst] = Position(instrument=inst, qty=q1, avg_cost=avg,
                                         market_value_usd=mv, risk_usd=abs(mv))

    def _risk(self, pos: Position) -> float:
        from pm_agent.broker.ib import position_risk_usd

        if pos.instrument.kind not in _STOP_KINDS:
            return abs(pos.market_value_usd)
        price = abs(pos.market_value_usd) / (abs(pos.qty) * pos.instrument.multiplier)
        return position_risk_usd(pos.instrument, pos.qty, price, self._orders.values())
