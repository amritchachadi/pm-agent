"""In-memory test doubles. ``FakeBroker`` implements ``pm_agent.broker.base.Broker``.

Quick reference (used by Tasks 9–12)::

    fb = FakeBroker(account="DU123", nav=10_000.0, mandate=None)
    fb.set_quote(inst, bid=99.9, ask=100.1, last=100.0, ts=None)   # scriptable quotes
    fb.set_liquidity(inst, Liquidity(...)); fb.set_bars("SPY", df)
    fb.add_position(Position(...))          # seed holdings (e.g. the owner's manual ones)
    fb.add_open_order(OpenOrder(...))       # seed working orders (e.g. after a "restart")
    ids = await fb.place_entry(p)           # -> [entry_id] or [entry_id, stop_id]
    await fb.emit_fill(entry_id, qty=6, price=100.0)   # calls on_fill callbacks
    await fb.emit_order_status(entry_id, "Cancelled")  # calls on_order_status callbacks
    await fb.emit_disconnect()              # calls on_disconnect callbacks

Recorded calls: ``placed_entries`` / ``placed_exits`` (Proposals), ``cancelled`` (order
IDs), ``stop_qty_changes`` ((order ID, qty)). ``fail_next_place = Exc(...)`` makes the
next place_entry/place_exit raise it without recording anything.
"""

from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime

import pandas as pd

from pm_agent.broker.base import (
    BrokerModeError,
    FillEvent,
    OpenOrder,
    OrderUpdate,
    check_account,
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
                 mandate: Mandate | None = None) -> None:
        self.account = account
        self.nav = nav
        self.mandate = mandate
        self.connected = False
        self.quotes: dict[Instrument, Quote] = {}
        self.liquidities: dict[Instrument, Liquidity] = {}
        self.bar_frames: dict[str, pd.DataFrame] = {}
        self._positions: dict[Instrument, Position] = {}
        self._orders: dict[int, OpenOrder] = {}
        self._from_fills: set[Instrument] = set()  # positions whose risk_usd we derive
        self._next_id = 1
        self.placed_entries: list[Proposal] = []
        self.placed_exits: list[Proposal] = []
        self.cancelled: list[int] = []
        self.stop_qty_changes: list[tuple[int, int]] = []
        self.fail_next_place: Exception | None = None
        self._fill_cbs: list[Callable[[FillEvent], Awaitable[None]]] = []
        self._status_cbs: list[Callable[[OrderUpdate], Awaitable[None]]] = []
        self._disc_cbs: list[Callable[[], Awaitable[None]]] = []

    # --- scripting ---------------------------------------------------------------------

    def set_quote(self, inst: Instrument, bid: float | None, ask: float | None,
                  last: float | None = None, ts: datetime | None = None) -> None:
        self.quotes[inst] = Quote(bid=bid, ask=ask, last=last, ts=ts or datetime.now(UTC))

    def set_liquidity(self, inst: Instrument, liq: Liquidity) -> None:
        self.liquidities[inst] = liq

    def set_bars(self, symbol: str, df: pd.DataFrame) -> None:
        self.bar_frames[symbol] = df

    def add_position(self, pos: Position) -> None:
        """Seed a holding; it is returned verbatim (its risk_usd is not recomputed)."""
        self._positions[pos.instrument] = pos
        self._from_fills.discard(pos.instrument)

    def add_open_order(self, order: OpenOrder) -> None:
        self._orders[order.ib_order_id] = order
        self._next_id = max(self._next_id, order.ib_order_id + 1)

    def order(self, ib_order_id: int) -> OpenOrder:
        return self._orders[ib_order_id]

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

    async def bars(self, symbol: str, days: int) -> pd.DataFrame:
        df = self.bar_frames.get(symbol)
        if df is None:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"],
                                index=pd.DatetimeIndex([]), dtype=float)
        return df.tail(days)

    async def liquidity(self, inst: Instrument) -> Liquidity:
        return self.liquidities.get(inst, Liquidity(adv=None, spread_pct=None, open_interest=None))

    # --- Broker: orders ----------------------------------------------------------------

    def _guard(self) -> None:
        if self.mandate is not None and self.mandate.mode == "dry_run":
            raise BrokerModeError("order call in dry_run")
        if self.fail_next_place is not None:
            exc, self.fail_next_place = self.fail_next_place, None
            raise exc

    def _new_order(self, ref: str, inst: Instrument, side: str, qty: float,
                   kind: str, price: float | None) -> int:
        oid = self._next_id
        self._next_id += 1
        self._orders[oid] = OpenOrder(order_ref=ref, ib_order_id=oid, instrument=inst,
                                      side=side, qty=float(qty), filled=0.0, kind=kind,  # type: ignore[arg-type]
                                      price=price)
        return oid

    async def place_entry(self, p: Proposal) -> list[int]:
        self._guard()
        self.placed_entries.append(p)
        ids = [self._new_order(p.order_ref, p.instrument, p.side, p.qty, "entry", p.limit_price)]
        if p.stop_price is not None and p.instrument.kind in _STOP_KINDS:
            stop_side = "SELL" if p.side == "BUY" else "BUY"
            ids.append(self._new_order(p.order_ref, p.instrument, stop_side, p.qty, "stop",
                                       p.stop_price))
        return ids

    async def place_exit(self, p: Proposal) -> list[int]:
        """Cancels the instrument's working stops (trim: shrinks them by p.qty) first."""
        self._guard()
        self.placed_exits.append(p)
        to_remove = float(p.qty)
        for o in [o for o in self._orders.values() if o.kind == "stop" and o.instrument == p.instrument]:
            left = o.qty - o.filled
            if p.kind != "trim" or left <= to_remove:
                await self.cancel(o.ib_order_id)
                to_remove -= left
            elif to_remove > 0:
                await self.modify_stop_qty(o.ib_order_id, int(left - to_remove))
                to_remove = 0
        return [self._new_order(p.order_ref, p.instrument, p.side, p.qty, "exit", p.limit_price)]

    async def cancel(self, ib_order_id: int) -> None:
        if ib_order_id not in self._orders:
            raise LookupError(f"no open order {ib_order_id}")
        self.cancelled.append(ib_order_id)
        del self._orders[ib_order_id]

    async def modify_stop_qty(self, ib_order_id: int, qty: int) -> None:
        if self.mandate is not None and self.mandate.mode == "dry_run":
            raise BrokerModeError("modify_stop_qty in dry_run")
        o = self._orders[ib_order_id]
        if o.kind != "stop":
            raise PermissionError(f"order {ib_order_id} is not a stop")
        self.stop_qty_changes.append((ib_order_id, qty))
        self._orders[ib_order_id] = replace(o, qty=float(qty))

    # --- event emitters ----------------------------------------------------------------

    async def emit_fill(self, ib_order_id: int, qty: float, price: float,
                        ts: datetime | None = None, update_positions: bool = True) -> FillEvent:
        """Fill ``qty`` of an open order at ``price``: updates the order (removed when
        complete), the position (unless ``update_positions=False``) and calls on_fill."""
        o = self._orders[ib_order_id]
        cum = o.filled + qty
        if cum >= o.qty:
            del self._orders[ib_order_id]
        else:
            self._orders[ib_order_id] = replace(o, filled=cum)
        if update_positions:
            self._apply_fill(o.instrument, qty if o.side == "BUY" else -qty, price)
        ev = FillEvent(order_ref=o.order_ref, ib_order_id=ib_order_id, qty=float(qty),
                       cum_qty=float(cum), price=price, ts=ts or datetime.now(UTC), kind=o.kind)
        for cb in self._fill_cbs:
            await cb(ev)
        return ev

    async def emit_order_status(self, ib_order_id: int, status: str) -> OrderUpdate:
        """Status change for an order; "Cancelled"/"Inactive"/"Filled" remove it."""
        o = self._orders[ib_order_id]
        if status in ("Cancelled", "ApiCancelled", "Inactive", "Filled"):
            del self._orders[ib_order_id]
        up = OrderUpdate(order_ref=o.order_ref, ib_order_id=ib_order_id, status=status,
                         filled=o.filled, remaining=o.qty - o.filled,
                         avg_fill_price=0.0, kind=o.kind)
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
