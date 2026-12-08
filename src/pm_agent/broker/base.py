"""Broker interface (spec §7, §8). The only code that talks to IBKR implements this.

Order references
----------------
Every order the agent places carries an IB ``orderRef`` built from the proposal's
``order_ref`` (``pm-<proposal id>``) and the order's role:

* ``pm-<id>``       entry (the bracket parent / single entry order)
* ``pm-<id>:stop``  protective stop attached to that entry
* ``pm-<id>:exit``  exit / trim / expiry close (``<id>`` is the exit proposal's id)

``OpenOrder.order_ref`` and ``FillEvent.order_ref`` carry the proposal's ``order_ref``
(the role suffix stripped) and ``kind`` carries the role, so callers map an order or
fill straight to its proposal.

Orders without a ``pm-`` reference are the owner's manual orders. They are reported with
``kind="entry"`` and their raw reference (possibly ``""``) so they count toward limits,
but the agent never cancels or modifies them: use ``is_agent_ref(order_ref)`` to tell.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

import pandas as pd

from pm_agent.config import Mandate
from pm_agent.models import Instrument, Position, Proposal, Quote
from pm_agent.risk.limits import Liquidity

OrderKind = Literal["entry", "stop", "exit"]
_KINDS: tuple[OrderKind, ...] = ("entry", "stop", "exit")
AGENT_PREFIX = "pm-"


class AccountSafetyError(RuntimeError):
    """The connected account is not one the mandate allows trading on."""


class BrokerModeError(RuntimeError):
    """An order-changing call was made in a mode that forbids it (dry_run)."""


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
    order_ref: str
    ib_order_id: int
    qty: float  # shares/contracts in this fill
    cum_qty: float  # filled so far on the order
    price: float
    ts: datetime  # tz-aware UTC
    kind: OrderKind


@dataclass(frozen=True)
class OrderUpdate:
    """An order status change (IB ``orderStatusEvent``)."""

    order_ref: str
    ib_order_id: int
    status: str  # IB status: Submitted, Filled, Cancelled, Inactive, ...
    filled: float
    remaining: float
    avg_fill_price: float
    kind: OrderKind


def role_order_ref(order_ref: str, kind: OrderKind) -> str:
    """IB orderRef for the order with role ``kind`` of proposal ``order_ref``."""
    if kind not in _KINDS:
        raise ValueError(f"unknown order kind {kind!r}")
    return order_ref if kind == "entry" else f"{order_ref}:{kind}"


def parse_order_ref(raw: str | None) -> tuple[str, OrderKind] | None:
    """``(proposal order_ref, kind)`` for an agent orderRef, else None (manual order)."""
    if not raw or not raw.startswith(AGENT_PREFIX):
        return None
    base, sep, role = raw.partition(":")
    if not sep:
        return base, "entry"
    if role in ("stop", "exit"):
        return base, role  # type: ignore[return-value]
    return None


def is_agent_ref(order_ref: str | None) -> bool:
    return bool(order_ref) and order_ref.startswith(AGENT_PREFIX)  # type: ignore[union-attr]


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
        """Connect, check the account against the mandate, return the account ID."""
        ...

    async def disconnect(self) -> None: ...

    def is_connected(self) -> bool: ...

    def on_disconnect(self, cb: DisconnectCallback) -> None: ...

    def on_fill(self, cb: FillCallback) -> None: ...

    def on_order_status(self, cb: StatusCallback) -> None: ...

    async def nav_usd(self) -> float: ...

    async def positions(self) -> list[Position]: ...

    async def open_orders(self) -> list[OpenOrder]: ...

    async def quote(self, inst: Instrument) -> Quote: ...

    async def bars(self, symbol: str, days: int) -> pd.DataFrame:
        """Last ``days`` daily bars: columns open high low close volume, DatetimeIndex."""
        ...

    async def liquidity(self, inst: Instrument) -> Liquidity: ...

    async def place_entry(self, p: Proposal) -> list[int]:
        """Limit entry (+ GTC stop child for STK/FUT with a stop). Returns IB order IDs,
        entry first, then the stop if any."""
        ...

    async def place_exit(self, p: Proposal) -> list[int]:
        """Limit exit; cancels (exit/expiry_close) or shrinks (trim) the working stop first."""
        ...

    async def cancel(self, ib_order_id: int) -> None: ...

    async def modify_stop_qty(self, ib_order_id: int, qty: int) -> None: ...
