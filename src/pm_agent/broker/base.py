"""Broker interface (spec §7, §8). The only code that talks to IBKR implements this.

Order references
----------------
Every order the agent places carries an IB ``orderRef`` built from the proposal's
``order_ref`` (``pm-<proposal id>``) and the order's role:

* ``pm-<id>``       entry (the bracket parent / single entry order)
* ``pm-<id>:stop``  protective stop attached to that entry
* ``pm-<id>:stop2`` a second stop for that entry: the gap a bracket child may not cover
  (a bracket child is never raised above its entry's size). Parsed as role ``stop``.
* ``pm-<id>:exit``  exit / trim / expiry close (``<id>`` is the exit proposal's id)

``OpenOrder.order_ref`` and ``FillEvent.order_ref`` carry the proposal's ``order_ref``
(the role suffix stripped) and ``kind`` carries the role, so callers map an order or
fill straight to its proposal.

Orders without a ``pm-`` reference are the owner's manual orders. They are reported with
``kind="entry"`` and their raw reference (possibly ``""``) so they count toward limits,
but the agent never cancels or modifies them: use ``is_agent_ref(order_ref)`` to tell.

Exits (spec §7: the stop stays live at IBKR)
-------------------------------------------
``place_exit`` on a position with a working agent stop first cancels that stop and waits
for IB to confirm the cancel; if it cannot confirm, or the stop already has a fill, it
raises ``ExitAborted`` and sends nothing. It then transmits a fresh GTC stop (same price,
full held qty, ref ``pm-<entry id>:stop``) and the DAY limit exit together in one OCA group
(``ocaType=2``: a fill on either reduces the other), so the position stays protected if
the exit never fills and cannot be oversold. Trims use the same flow.

Spreads: IB reports spread positions as separate option legs; reassembling them into a
SPREAD instrument is the caller's job. A SPREAD exit is sent as a BAG with the proposal's
side (SELL to close a debit spread, which reverses every leg's action).
"""

from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal, Protocol, runtime_checkable

import pandas as pd

from pm_agent.config import Mandate
from pm_agent.models import Instrument, OptionLeg, Position, Proposal, Quote
from pm_agent.risk.limits import Liquidity

OrderKind = Literal["entry", "stop", "exit"]
StopRole = Literal["stop", "stop2"]
_KINDS: tuple[OrderKind, ...] = ("entry", "stop", "exit")
AGENT_PREFIX = "pm-"


class AccountSafetyError(RuntimeError):
    """The connected account is not one the mandate allows trading on."""


class BrokerModeError(RuntimeError):
    """An order-changing call was made in a mode that forbids it (dry_run)."""


class ExitAborted(RuntimeError):
    """``place_exit`` sent nothing: the working stop's cancel was not confirmed, or the
    stop had already (partly) filled. ``reason`` says which. If the cancel was sent but
    not confirmed, the stop may still end up cancelled: re-read open orders and re-arm
    with ``place_stop`` if needed."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class OpenOrder:
    order_ref: str  # proposal order_ref ("pm-<id>"), or the raw ref of a manual order
    ib_order_id: int
    instrument: Instrument
    side: Literal["BUY", "SELL"]
    qty: float
    filled: float
    kind: OrderKind
    price: float | None = None  # limit price for LMT, trigger for STP


@dataclass(frozen=True)
class FillEvent:
    """One execution. Fills of the owner's manual orders arrive too (with their raw ref
    and kind "entry"): consumers must check ``is_agent_ref(order_ref)`` before acting."""

    order_ref: str
    ib_order_id: int
    qty: float  # shares/contracts in this fill
    cum_qty: float  # filled so far on the order
    price: float
    ts: datetime  # tz-aware UTC
    kind: OrderKind


@dataclass(frozen=True)
class OrderUpdate:
    """An order status change (IB ``orderStatusEvent``). Includes the owner's manual
    orders: consumers must check ``is_agent_ref(order_ref)`` before acting."""

    order_ref: str
    ib_order_id: int
    status: str  # IB status: Submitted, Filled, Cancelled, Inactive, ...
    filled: float
    remaining: float
    avg_fill_price: float
    kind: OrderKind
    # IB's latest error for the order (code and text), if any: ib_async reports a
    # rejected order as Cancelled (or Inactive) with the reason in its trade log.
    error_code: int = 0
    reason: str = ""


# IB error codes that mean "cancelled as asked", not a rejection.
CANCEL_CONFIRM_CODES = frozenset({202, 10148})


def is_rejection(u: OrderUpdate) -> bool:
    """True if a terminal status is IB refusing or killing the order, not a cancel the
    owner or the agent asked for."""
    if u.status in ("Inactive", "Rejected"):
        return True
    return u.error_code != 0 and u.error_code not in CANCEL_CONFIRM_CODES


def role_order_ref(order_ref: str, kind: OrderKind) -> str:
    """IB orderRef for the order with role ``kind`` of proposal ``order_ref``."""
    if kind not in _KINDS:
        raise ValueError(f"unknown order kind {kind!r}")
    return order_ref if kind == "entry" else f"{order_ref}:{kind}"


def stop_order_ref(entry_order_ref: str, role: StopRole = "stop") -> str:
    """IB orderRef of a protective stop of the entry ``entry_order_ref``."""
    if role not in ("stop", "stop2"):
        raise ValueError(f"unknown stop role {role!r}")
    return f"{entry_order_ref}:{role}"


def parse_order_ref(raw: str | None) -> tuple[str, OrderKind] | None:
    """``(proposal order_ref, kind)`` for an agent orderRef, else None (manual order).
    A ``stop2`` (gap stop) parses as kind ``stop``."""
    if not raw or not raw.startswith(AGENT_PREFIX):
        return None
    base, sep, role = raw.partition(":")
    if not sep:
        return base, "entry"
    if role in ("stop", "exit"):
        return base, role  # type: ignore[return-value]
    if role == "stop2":
        return base, "stop"
    return None


def is_agent_ref(order_ref: str | None) -> bool:
    return bool(order_ref) and order_ref.startswith(AGENT_PREFIX)  # type: ignore[union-attr]


def spread_leg_instrument(spread: Instrument, leg: OptionLeg) -> Instrument:
    """How the broker reports one leg of ``spread``: a single-leg OPT (FOP off SMART)."""
    kind = "OPT" if spread.exchange == "SMART" else "FOP"
    return spread.model_copy(update={"kind": kind,
                                     "legs": (leg.model_copy(update={"ratio": 1}),)})


def held_units(inst: Instrument, held_of: Callable[[Instrument], float]) -> float:
    """Signed units of ``inst`` held, given ``held_of`` (signed quantity per reported
    instrument). A SPREAD, which IB reports as its legs, counts the complete spreads
    across them; mismatched legs count 0."""
    if inst.kind != "SPREAD":
        return held_of(inst)
    units = [held_of(spread_leg_instrument(inst, leg)) / leg.ratio for leg in inst.legs]
    if not units or not (all(u > 0 for u in units) or all(u < 0 for u in units)):
        return 0
    n = int(min(abs(u) for u in units))
    return n if units[0] > 0 else -n


def stop_room(agent_qty: float, orders: Iterable["OpenOrder"], instrument: Instrument,
              side: str) -> float:
    """The one definition of stop room, used by the executor and by ``place_stop``: the
    agent quantity to protect minus what live agent stops on ``instrument`` and ``side``
    already cover (their remaining quantity). Manual orders never count."""
    return agent_qty - sum(o.qty - o.filled for o in orders
                           if o.kind == "stop" and o.instrument == instrument
                           and o.side == side and is_agent_ref(o.order_ref))


def check_account(account: str, mandate: Mandate) -> None:
    """Refuse accounts the mandate does not allow (constraints: live disabled ⇒ DU only).

    * ``live_trading: false`` ⇒ account must be a paper account (``DU…``).
    * ``mode: live`` requires ``live_trading: true``.
    * ``mode: paper`` requires a paper account, whatever ``live_trading`` says.
    """
    if not account:
        raise AccountSafetyError("no account ID reported by the gateway")
    paper = account.startswith("DU")
    if mandate.mode == "live" and not mandate.live_trading:
        raise AccountSafetyError("mode is live but live_trading is false; refusing to start")
    if not mandate.live_trading and not paper:
        raise AccountSafetyError(
            f"account {account} is not a paper account and live_trading is false; refusing to start"
        )
    if mandate.mode == "paper" and not paper:
        raise AccountSafetyError(f"mode is paper but account {account} is not a paper account")


FillCallback = Callable[[FillEvent], Awaitable[None]]
StatusCallback = Callable[[OrderUpdate], Awaitable[None]]
DisconnectCallback = Callable[[], Awaitable[None]]


@runtime_checkable
class Broker(Protocol):
    async def connect(self) -> str:
        """Connect, check the account against the mandate, return the account ID.
        Not idempotent: call only when disconnected (after a disconnect, to reconnect)."""
        ...

    async def disconnect(self) -> None: ...

    def is_connected(self) -> bool: ...

    def link_lost(self) -> bool:
        """IB has reported its own link down and not yet back up."""
        ...

    async def link_ok(self) -> bool:
        """Whether IB still answers: a connected gateway can have lost IB's servers."""
        ...

    def on_disconnect(self, cb: DisconnectCallback) -> None: ...

    def on_fill(self, cb: FillCallback) -> None: ...

    def on_order_status(self, cb: StatusCallback) -> None: ...

    async def nav_usd(self) -> float: ...

    async def positions(self) -> list[Position]: ...

    async def open_orders(self) -> list[OpenOrder]: ...

    async def executions(self, since: datetime | None) -> list[FillEvent]:
        """Executions at or after ``since`` (None: all IB still reports, i.e. the current
        day), mapped exactly like live fills: agent and manual, oldest first. Used to
        backfill fills missed while disconnected or down."""
        ...

    async def quote(self, inst: Instrument) -> Quote: ...

    async def bars(self, symbol: str, days: int,
                   kind: Literal["STK", "IND"] = "STK") -> pd.DataFrame:
        """Last ``days`` daily bars: columns open high low close volume, DatetimeIndex.
        ``kind="IND"`` reads an index (VIX, SPX, TNX, ...) instead of a stock."""
        ...

    async def liquidity(self, inst: Instrument) -> Liquidity: ...

    async def option_chain(self, symbol: str) -> tuple[list[date], list[float]]:
        """Listed expiries and strikes of ``symbol``'s stock options, sorted."""
        ...

    async def option_strikes(self, symbol: str, expiry: date) -> list[float]:
        """Strikes listed for ``symbol``'s options expiring ``expiry``, sorted."""
        ...

    async def implied_vol(self, symbol: str) -> float | None:
        """The underlying's implied volatility in percent, or None if unavailable."""
        ...

    async def place_entry(self, p: Proposal) -> list[int]:
        """Limit entry (+ GTC stop child for STK/FUT with a stop). Returns IB order IDs,
        entry first, then the stop if any."""
        ...

    async def place_exit(self, p: Proposal) -> list[int]:
        """DAY limit exit (exit/trim/expiry_close). With a working agent stop: confirmed
        cancel, then stop + exit in one OCA group; returns [exit_id, new_stop_id].
        Without one: returns [exit_id]. Raises ExitAborted (nothing sent) if the stop's
        cancel is not confirmed or the stop has a fill, or (without a stop) if the side
        or qty does not reduce the held position. See module docstring."""
        ...

    async def place_stop(self, entry_order_ref: str, instrument: Instrument, qty: int,
                         stop_price: float, *, agent_qty: int | None = None,
                         role: StopRole = "stop") -> int:
        """GTC stop (ref ``<entry_order_ref>:<role>``) on the opposite side of the held
        position, e.g. to re-arm protection after a partly filled entry is cancelled.
        Refuses (ValueError) a ``qty`` above ``stop_room(agent_qty, ...)``, where
        ``agent_qty`` is the caller's agent holding (capped at the held position;
        ``None``: the whole held position), and (RuntimeError) a ref already open."""
        ...

    async def cancel(self, ib_order_id: int) -> None: ...

    async def modify_stop_qty(self, ib_order_id: int, qty: int) -> None: ...
