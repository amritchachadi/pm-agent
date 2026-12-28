"""ib_async adapter: the only code that talks to IBKR (spec §8).

Pure builders/converters at the top (unit-tested without a gateway), ``IBBroker`` below.

Instrument normalization
------------------------
``risk.limits`` matches exits to held positions by full ``Instrument`` equality, so every
Instrument this module produces has one canonical form (proposals must use the same):

* STK: exchange "SMART", multiplier 1.0, no legs, expiry None.
* OPT: exchange "SMART", multiplier from the contract (100.0), one ``OptionLeg`` with
  ratio +1 describing the contract, top-level expiry None (the leg carries it). Long or
  short is carried by ``Position.qty`` / the order side, never by the leg ratio.
* FUT: exchange = the futures exchange (e.g. "CME"), multiplier from the contract,
  expiry = last trade date.
* FOP: like OPT but exchange = the futures exchange.
* SPREAD: exchange "SMART", multiplier of the legs, legs with ratio +n (BUY) / -n (SELL).
  IB reports spread positions as separate OPT legs; only orders appear as BAG.
* currency is the contract's (USD for everything the agent trades).

Exits and spreads: see ``pm_agent.broker.base`` (confirmed stop cancel, then stop + exit
in one OCA group; SPREAD exits go as a BAG with the proposal's side, i.e. every leg's
action reversed when closing; reassembling spread legs into a SPREAD is the caller's job).
"""

import asyncio
import logging
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

import pandas as pd
from ib_async import (
    IB,
    Bag,
    ComboLeg,
    Contract,
    ExecutionFilter,
    Fill,
    Forex,
    Future,
    FuturesOption,
    Index,
    LimitOrder,
    Option,
    Order,
    OrderStatus,
    Stock,
    StopOrder,
    Ticker,
    Trade,
)

from pm_agent.broker.base import (
    AccountSafetyError,
    BrokerModeError,
    DisconnectCallback,
    ExitAborted,
    FillCallback,
    FillEvent,
    OpenOrder,
    OrderKind,
    OrderUpdate,
    StatusCallback,
    StopRole,
    check_account,
    held_units,
    is_agent_ref,
    parse_order_ref,
    role_order_ref,
    stop_order_ref,
    stop_room,
)
from pm_agent.config import Mandate
from pm_agent.models import Instrument, OptionLeg, Position, Proposal, Quote
from pm_agent.risk.limits import Liquidity

log = logging.getLogger(__name__)

# FX is dark Fri ~22:00 to Sun ~22:00 UTC; a last-good rate this old is still usable
# (logged as stale). Older than this, fail loudly rather than size on a dead number.
FX_STALE_MAX_AGE = timedelta(days=5)

_STOP_KINDS = {"STK", "FUT"}
_EXIT_KINDS = {"exit", "trim", "expiry_close"}
_OPTION_KINDS = {"OPT", "FOP", "SPREAD"}
_ADV_DAYS = 20
_REQ_TIMEOUT_S = 15.0
# Delayed option quotes can come back empty (e.g. at 14:45 Dublin, the delayed feed has
# only just reached the 09:30 ET open): ask each spread leg up to this many times.
_LEG_QUOTE_TRIES = 5
_LEG_RETRY_S = 2.0
_OI_WAIT_S = 4.0
# How long to wait for the underlying's implied volatility (generic tick 106).
_IV_WAIT_S = 4.0
STOP_CANCEL_TIMEOUT_S = 10.0  # how long place_exit waits for IB to confirm a stop cancel
OCA_REDUCE_WITH_BLOCK = 2  # IB ocaType: a fill on one order reduces the others
_PLACE_STOP_KINDS = {"STK", "FUT", "FOP"}
# IB documents ocaType 2 as "reduce with block", possibly proportionally: a trim could
# then leave part of the position without a stop. Off until verified on paper.
TRIMS_ENABLED = False


# --- small helpers ----------------------------------------------------------------------

def _num(x: Any) -> float | None:
    """Finite float or None (IB uses None, NaN and -1 for "no number")."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _price(x: Any) -> float | None:
    v = _num(x)
    return v if v is not None and v > 0 else None


def _ymd(d: date) -> str:
    return d.strftime("%Y%m%d")


def _parse_ymd(s: str) -> date:
    s = (s or "").strip()[:8]
    if len(s) != 8:
        raise ValueError(f"need a full YYYYMMDD expiry, got {s!r}")
    return datetime.strptime(s, "%Y%m%d").date()


def _mult_str(m: float) -> str:
    return f"{m:g}"


def _mult(c: Contract, default: float) -> float:
    v = _num(c.multiplier) if c.multiplier else None
    return v if v else default


# --- instruments <-> contracts ----------------------------------------------------------

def to_contract(inst: Instrument, leg_con_ids: Sequence[int] | None = None) -> Contract:
    """IB contract for ``inst``. SPREAD needs the qualified legs' conIds (same order as
    ``inst.legs``) and returns a ``Bag``."""
    k = inst.kind
    if k == "STK":
        return Stock(inst.symbol, inst.exchange, inst.currency)
    if k == "FUT":
        if inst.expiry is None:
            raise ValueError("future needs an expiry")
        return Future(inst.symbol, _ymd(inst.expiry), inst.exchange,
                      multiplier=_mult_str(inst.multiplier), currency=inst.currency)
    if k in ("OPT", "FOP"):
        if len(inst.legs) != 1:
            raise ValueError(f"{k} needs exactly one leg, got {len(inst.legs)}")
        leg = inst.legs[0]
        cls = Option if k == "OPT" else FuturesOption
        return cls(inst.symbol, _ymd(leg.expiry), leg.strike, leg.right, inst.exchange,
                   multiplier=_mult_str(inst.multiplier), currency=inst.currency)
    if k == "SPREAD":
        if not leg_con_ids or len(leg_con_ids) != len(inst.legs) or len(inst.legs) < 2:
            raise ValueError("SPREAD needs one qualified conId per leg (at least two legs)")
        return Bag(
            symbol=inst.symbol, exchange="SMART", currency=inst.currency,
            comboLegs=[
                ComboLeg(conId=cid, ratio=abs(leg.ratio),
                         action="BUY" if leg.ratio > 0 else "SELL", exchange="SMART")
                for cid, leg in zip(leg_con_ids, inst.legs, strict=True)
            ],
        )
    raise ValueError(f"unsupported instrument kind {k}")


def spread_leg_contracts(inst: Instrument) -> list[Contract]:
    """Unqualified leg contracts of a SPREAD, in leg order. Equity options when the
    exchange is SMART, futures options otherwise."""
    if inst.kind != "SPREAD":
        raise ValueError("not a spread")
    kind = "OPT" if inst.exchange == "SMART" else "FOP"
    return [
        to_contract(inst.model_copy(update={"kind": kind, "legs": (leg.model_copy(update={"ratio": 1}),)}))
        for leg in inst.legs
    ]


def instrument_from_contract(c: Contract) -> Instrument:
    """Canonical Instrument for an STK/OPT/FUT/FOP contract (see module docstring)."""
    st = c.secType
    cur = c.currency or "USD"
    if st == "STK":
        return Instrument(kind="STK", symbol=c.symbol, multiplier=1.0, currency=cur)
    if st == "FUT":
        return Instrument(kind="FUT", symbol=c.symbol, multiplier=_mult(c, 1.0),
                          expiry=_parse_ymd(c.lastTradeDateOrContractMonth),
                          exchange=c.exchange or c.primaryExchange, currency=cur)
    if st in ("OPT", "FOP"):
        leg = OptionLeg(right=c.right[:1].upper(), strike=float(c.strike),  # type: ignore[arg-type]
                        expiry=_parse_ymd(c.lastTradeDateOrContractMonth), ratio=1)
        exchange = "SMART" if st == "OPT" else (c.exchange or c.primaryExchange)
        return Instrument(kind=st, symbol=c.symbol, multiplier=_mult(c, 100.0),
                          legs=(leg,), exchange=exchange, currency=cur)
    raise ValueError(f"unsupported contract type {st!r} ({c.symbol})")


def instrument_from_bag(bag: Contract, leg_contracts: Mapping[int, Contract]) -> Instrument:
    """SPREAD Instrument from a BAG contract and its legs' contracts keyed by conId."""
    legs: list[OptionLeg] = []
    mult = 100.0
    for cl in bag.comboLegs:
        leg_c = leg_contracts[cl.conId]
        one = instrument_from_contract(leg_c)
        if one.kind not in ("OPT", "FOP"):
            raise ValueError(f"spread leg {leg_c.symbol} is {one.kind}, not an option")
        mult = one.multiplier
        sign = 1 if cl.action == "BUY" else -1
        legs.append(one.legs[0].model_copy(update={"ratio": sign * cl.ratio}))
    first = leg_contracts[bag.comboLegs[0].conId]
    exchange = "SMART" if first.secType == "OPT" else (first.exchange or "SMART")
    return Instrument(kind="SPREAD", symbol=bag.symbol, multiplier=mult, legs=tuple(legs),
                      exchange=exchange, currency=bag.currency or "USD")


# --- orders -----------------------------------------------------------------------------

def _opposite(side: str) -> str:
    return "SELL" if side == "BUY" else "BUY"


def build_entry_orders(p: Proposal, next_id: Callable[[], int]) -> list[Order]:
    """Limit DAY entry; STK/FUT with a stop get a GTC stop child (bracket: parent
    transmit=False, child transmit=True so both go live together)."""
    if p.kind != "entry":
        raise ValueError(f"build_entry_orders needs an entry proposal, got {p.kind}")
    with_stop = p.stop_price is not None and p.instrument.kind in _STOP_KINDS
    parent = LimitOrder(p.side, p.qty, p.limit_price, orderId=next_id(), tif="DAY",
                        orderRef=role_order_ref(p.order_ref, "entry"), transmit=not with_stop)
    if not with_stop:
        return [parent]
    child = StopOrder(_opposite(p.side), p.qty, p.stop_price, orderId=next_id(), tif="GTC",
                      parentId=parent.orderId, orderRef=role_order_ref(p.order_ref, "stop"),
                      transmit=True)
    return [parent, child]


def build_exit_order(p: Proposal, next_id: Callable[[], int]) -> Order:
    if p.kind not in _EXIT_KINDS:
        raise ValueError(f"build_exit_order needs an exit/trim/expiry_close proposal, got {p.kind}")
    return LimitOrder(p.side, p.qty, p.limit_price, orderId=next_id(), tif="DAY",
                      orderRef=role_order_ref(p.order_ref, "exit"), transmit=True)


def build_stop_order(entry_order_ref: str, side: str, qty: float, stop_price: float,
                     next_id: Callable[[], int], role: StopRole = "stop") -> Order:
    """Stand-alone GTC protective stop for the position opened by ``entry_order_ref``
    (ref ``<entry_order_ref>:<role>``)."""
    if parse_order_ref(entry_order_ref) != (entry_order_ref, "entry"):
        raise ValueError(f"{entry_order_ref!r} is not an agent entry order_ref")
    if not qty > 0 or not (_price(stop_price)):
        raise ValueError("stop needs a positive qty and price")
    return StopOrder(side, qty, stop_price, orderId=next_id(), tif="GTC",
                     orderRef=stop_order_ref(entry_order_ref, role), transmit=True)


def build_protected_exit(p: Proposal, entry_order_ref: str, stop_price: float,
                         held_qty: float, next_id: Callable[[], int]) -> list[Order]:
    """[exit, stop] for a position that had a working stop: DAY limit exit plus a GTC stop
    for the full held qty, one OCA group with ocaType 2 so a fill on either reduces the
    other (the stop shrinks as a trim fills; nothing is oversold)."""
    if held_qty == 0:
        raise ValueError("no position held")
    reduce_side = "SELL" if held_qty > 0 else "BUY"
    if p.side != reduce_side:
        raise ValueError(f"{p.side} does not reduce a position of {held_qty:g}")
    if p.qty > abs(held_qty):
        raise ValueError(f"exit qty {p.qty} exceeds held {abs(held_qty):g}")
    exit_o = build_exit_order(p, next_id)
    stop_o = build_stop_order(entry_order_ref, reduce_side, abs(held_qty), stop_price, next_id)
    for o in (exit_o, stop_o):
        o.ocaGroup = f"oca-{p.id}"
        o.ocaType = OCA_REDUCE_WITH_BLOCK
        o.transmit = True
    return [exit_o, stop_o]


def _order_price(o: Order) -> float | None:
    return _num(o.auxPrice) if o.orderType.startswith("STP") else _num(o.lmtPrice)


def _kind_and_ref(raw: str | None) -> tuple[str, OrderKind]:
    parsed = parse_order_ref(raw)
    return parsed if parsed else (raw or "", "entry")


# --- market data ------------------------------------------------------------------------

def ticker_to_quote(t: Ticker, now: datetime | None = None) -> Quote:
    ts = t.time or now or datetime.now(UTC)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return Quote(bid=_price(t.bid), ask=_price(t.ask), last=_price(t.last), ts=ts)


def spread_quote_from_legs(legs: Sequence[tuple[float, Quote]]) -> Quote:
    """The natural market of a spread from its legs' quotes, ``(signed ratio, quote)``:
    bid = what selling the spread fetches (long legs at their bid, short legs bought
    back at their ask), ask = what buying it costs. A missing leg side leaves that side
    None. Time is the oldest leg's."""
    bid: float | None = 0.0
    ask: float | None = 0.0
    for ratio, q in legs:
        n = abs(ratio)
        lb, la = (q.bid, q.ask) if ratio > 0 else (q.ask, q.bid)
        sign = 1 if ratio > 0 else -1
        bid = None if bid is None or lb is None else bid + sign * n * lb
        ask = None if ask is None or la is None else ask + sign * n * la
    return Quote(bid=bid, ask=ask, last=None, ts=min(q.ts for _, q in legs))


# Historical-data requests can stall (e.g. no index subscription): bound them.
HIST_TIMEOUT_S = 30.0

# Exchange of index contracts read via ``bars(kind="IND")``; others default to CBOE.
INDEX_EXCHANGES = {"DXY": "NYBOT"}


def bars_to_frame(bars: Iterable[Any]) -> pd.DataFrame:
    rows = [
        {"date": b.date, "open": _num(b.open), "high": _num(b.high), "low": _num(b.low),
         "close": _num(b.close), "volume": _num(b.volume)}
        for b in bars
    ]
    cols = ["open", "high", "low", "close", "volume"]
    if not rows:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], name="date"), dtype=float)
    df = pd.DataFrame(rows)
    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("date")), name="date")
    return df[cols].astype(float)


def _spread_pct(q: Quote) -> float | None:
    mid = q.mid
    if mid is None or q.bid is None or q.ask is None:
        return None
    return (q.ask - q.bid) / mid * 100


# --- account / FX -----------------------------------------------------------------------

def _nav_value(values: Iterable[Any]) -> tuple[float, str]:
    for v in values:
        if v.tag == "NetLiquidation" and v.currency and v.currency != "BASE":
            nav = _num(v.value)
            if nav is not None:
                return nav, v.currency
    raise ValueError("NetLiquidation not available in account values")


def _exchange_rates(values: Iterable[Any]) -> dict[str, float]:
    """IB ``ExchangeRate`` per currency X = units of base currency per 1 X."""
    out: dict[str, float] = {}
    for v in values:
        if v.tag == "ExchangeRate" and v.currency and v.currency != "BASE":
            r = _price(v.value)
            if r is not None:
                out[v.currency] = r
    return out


def usd_per_unit(values: Iterable[Any], base_usd: float | None = None) -> dict[str, float]:
    """USD per 1 unit of each currency IB reports a rate for (plus base and USD).

    Uses IB's ExchangeRate tags; if USD has none, ``base_usd`` (USD per 1 base, e.g. the
    Forex EURUSD midpoint) anchors the conversion. Raises if neither is available.
    """
    values = list(values)
    _, base = _nav_value(values)
    rates = _exchange_rates(values)
    rates.setdefault(base, 1.0)
    if base == "USD":
        usd_per_base = 1.0
    elif "USD" in rates:
        usd_per_base = 1.0 / rates["USD"]
    elif base_usd is not None and _price(base_usd) is not None:
        usd_per_base = float(base_usd)
    else:
        raise ValueError(f"no {base}->USD rate (no ExchangeRate for USD and no FX quote)")
    out = {cur: r * usd_per_base for cur, r in rates.items()}
    out["USD"] = 1.0
    return out


def nav_from_account_values(values: Iterable[Any], base_usd: float | None = None) -> float:
    """NetLiquidation (base currency) in USD. Prefers IB's ExchangeRate tag for USD
    (nav_usd = nav_base / rate); else ``base_usd`` (nav_usd = nav_base × base_usd)."""
    values = list(values)
    nav, base = _nav_value(values)
    return nav * usd_per_unit(values, base_usd)[base]


# --- positions --------------------------------------------------------------------------

def position_risk_usd(
    inst: Instrument, qty: float, market_price: float, open_orders: Iterable[OpenOrder]
) -> float:
    """Loss to the working protective stop for stocks/futures (uncovered quantity at
    market value, the worst case); abs market value for options (max loss = premium).
    In the instrument's currency."""
    size = abs(qty)
    mv = size * abs(market_price) * inst.multiplier
    if inst.kind not in _STOP_KINDS:
        return mv
    want_side = "SELL" if qty > 0 else "BUY"
    covered = 0.0
    risk = 0.0
    for o in open_orders:
        if o.kind != "stop" or o.instrument != inst or o.side != want_side or o.price is None:
            continue
        n = min(max(o.qty - o.filled, 0.0), size - covered)
        if n <= 0:
            continue
        dist = (market_price - o.price) if qty > 0 else (o.price - market_price)
        risk += max(dist, 0.0) * n * inst.multiplier
        covered += n
    return risk + (size - covered) * abs(market_price) * inst.multiplier


def fill_to_event(fill: Fill) -> FillEvent:
    ex = fill.execution
    ref, kind = _kind_and_ref(ex.orderRef)
    ts = fill.time or ex.time
    ts = ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
    return FillEvent(order_ref=ref, ib_order_id=int(ex.orderId), qty=float(ex.shares),
                     cum_qty=float(ex.cumQty), price=float(ex.price), ts=ts, kind=kind)


def executions_to_events(fills: Iterable[Fill]) -> list[FillEvent]:
    """FillEvents for a reqExecutions answer, oldest first. Like the live handler, a
    combo order counts once, by its BAG execution (its per-leg executions are dropped)."""
    fills = list(fills)
    bag_orders = {(f.execution.orderId, f.execution.permId) for f in fills
                  if f.contract.secType == "BAG"}
    events = [fill_to_event(f) for f in fills
              if f.contract.secType == "BAG"
              or (f.execution.orderId, f.execution.permId) not in bag_orders]
    return sorted(events, key=lambda e: e.ts)


def _last_error(trade: Trade) -> tuple[int, str]:
    """IB's latest error for the order (ib_async logs it on the trade: a rejection is
    reported as Cancelled with the error code and text in the log), else (0, "")."""
    for entry in reversed(trade.log or []):
        code = int(getattr(entry, "errorCode", 0) or 0)
        if code:
            return code, str(getattr(entry, "message", "") or "")
    return 0, ""


def trade_to_update(trade: Trade) -> OrderUpdate:
    ref, kind = _kind_and_ref(trade.order.orderRef)
    s = trade.orderStatus
    code, reason = _last_error(trade)
    return OrderUpdate(order_ref=ref, ib_order_id=int(trade.order.orderId), status=s.status,
                       filled=_num(s.filled) or 0.0, remaining=_num(s.remaining) or 0.0,
                       avg_fill_price=_num(s.avgFillPrice) or 0.0, kind=kind,
                       error_code=code, reason=reason)


# --- the adapter ------------------------------------------------------------------------

class IBBroker:
    """``Broker`` over ib_async. One instance per process; pass ``ib`` only in tests."""

    def __init__(self, mandate: Mandate, ib: IB | None = None,
                 cancel_timeout_s: float = STOP_CANCEL_TIMEOUT_S,
                 fx_load: Callable[[], tuple[float, datetime] | None] | None = None,
                 fx_save: Callable[[float, datetime], None] | None = None) -> None:
        self._m = mandate
        # Last good base->USD rate (USD per 1 base), for when FX is closed. ``fx_load`` /
        # ``fx_save`` persist it across restarts (a weekend restart has no live rate).
        self._fx_save: Callable[[float, datetime], None] | None = None
        self._fx_rate: float | None = None
        self._fx_ts: datetime | None = None
        self._fx_saved: tuple[float, datetime] | None = None
        self.attach_fx_store(fx_load, fx_save)
        self._cancel_timeout_s = cancel_timeout_s
        self._locks: dict[str, asyncio.Lock] = {}
        self._ib = ib if ib is not None else IB()
        self._account = ""
        self._fill_cbs: list[FillCallback] = []
        self._status_cbs: list[StatusCallback] = []
        self._disc_cbs: list[DisconnectCallback] = []
        self._tasks: set[asyncio.Task] = set()
        self._contracts: dict[Any, Contract] = {}
        self._ib.execDetailsEvent += self._on_exec
        self._ib.orderStatusEvent += self._on_status
        self._ib.disconnectedEvent += self._on_disconnected
        self._link_lost = False
        self._ib.errorEvent += self._on_error

    def attach_fx_store(self, load: Callable[[], tuple[float, datetime] | None] | None,
                        save: Callable[[float, datetime], None] | None) -> None:
        """Persist the last good base->USD rate (see ``_usd_rates``)."""
        self._fx_save = save
        if load is None:
            return
        try:
            loaded = load()
        except Exception:
            log.exception("could not load the saved FX rate")
            return
        if loaded is not None and self._fx_rate is None:
            self._fx_rate, self._fx_ts = loaded
            self._fx_saved = loaded

    # connection ----------------------------------------------------------------------

    async def connect(self) -> str:
        """Not idempotent: call only while disconnected (ib_async refuses a second
        connect on a live connection)."""
        m = self._m
        await self._ib.connectAsync(m.ib_host, m.ib_port, clientId=m.ib_client_id)
        accounts = list(self._ib.managedAccounts())
        try:
            if len(accounts) != 1:
                raise AccountSafetyError(f"expected one managed account, got {len(accounts)}")
            check_account(accounts[0], m)
        except Exception:
            self._ib.disconnect()
            raise
        self._account = accounts[0]
        self._link_lost = False
        # 1 = live data, 3 = delayed (dry_run, or paper on free delayed quotes).
        delayed = self._delayed()
        self._ib.reqMarketDataType(3 if delayed else 1)
        log.info("connected to IB account %s (mode %s, %s data)", self._account, m.mode,
                 "delayed" if delayed else "live")
        return self._account

    async def disconnect(self) -> None:
        self._ib.disconnect()

    def is_connected(self) -> bool:
        return bool(self._ib.isConnected())

    def link_lost(self) -> bool:
        return self._link_lost

    async def link_ok(self) -> bool:
        """The gateway keeps its API socket open after losing IB's servers, and requests
        then time out: ask for something only a live link answers."""
        if not self.is_connected():
            return False
        try:
            await asyncio.wait_for(self._ib.reqAllOpenOrdersAsync(), _REQ_TIMEOUT_S)
        except Exception as e:  # noqa: BLE001 - no answer, whatever the reason
            log.warning("IB link check failed (%s: %s)", type(e).__name__, e)
            return False
        self._link_lost = False
        return True

    def _on_error(self, req_id: int, code: int, msg: str, contract: Any = None) -> None:
        if code == 1100:  # gateway lost IB's servers
            self._link_lost = True
        elif code in (1101, 1102):  # restored
            self._link_lost = False

    def on_disconnect(self, cb: DisconnectCallback) -> None:
        self._disc_cbs.append(cb)

    def on_fill(self, cb: FillCallback) -> None:
        self._fill_cbs.append(cb)

    def on_order_status(self, cb: StatusCallback) -> None:
        self._status_cbs.append(cb)

    async def drain(self) -> None:
        """Wait for callbacks already dispatched (tests, graceful shutdown)."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    # event bridging (ib_async events are sync; callbacks are async) ------------------

    def _spawn(self, coro: Any) -> None:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_done)

    def _task_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.error("broker callback failed", exc_info=task.exception())

    def _on_exec(self, trade: Trade, fill: Fill) -> None:
        # A combo fills as one BAG execution (net price, spread qty) plus one execution
        # per leg, all with the order's orderRef. Emit only the BAG one.
        if trade is not None and trade.contract.secType == "BAG" and fill.contract.secType != "BAG":
            return
        ev = fill_to_event(fill)
        for cb in self._fill_cbs:
            self._spawn(cb(ev))

    def _on_status(self, trade: Trade) -> None:
        up = trade_to_update(trade)
        for cb in self._status_cbs:
            self._spawn(cb(up))

    def _on_disconnected(self) -> None:
        log.warning("disconnected from IB gateway")
        for cb in self._disc_cbs:
            self._spawn(cb())

    # contracts -----------------------------------------------------------------------

    async def _qualify(self, c: Contract) -> Contract:
        key = (c.secType, c.symbol, c.lastTradeDateOrContractMonth, c.strike, c.right,
               c.exchange, c.currency, c.multiplier, c.conId)
        if key in self._contracts:
            return self._contracts[key]
        (q,) = await asyncio.wait_for(self._ib.qualifyContractsAsync(c), _REQ_TIMEOUT_S)
        if q is None or isinstance(q, list) or not q.conId:
            raise LookupError(f"could not qualify {c.secType} {c.symbol} (ambiguous or unknown)")
        self._contracts[key] = q
        return q

    async def _contract(self, inst: Instrument) -> Contract:
        if inst.kind == "SPREAD":
            legs = [await self._qualify(c) for c in spread_leg_contracts(inst)]
            return to_contract(inst, leg_con_ids=[c.conId for c in legs])
        return await self._qualify(to_contract(inst))

    async def _by_con_id(self, con_id: int) -> Contract:
        return await self._qualify(Contract(conId=con_id))

    async def _instrument(self, c: Contract) -> Instrument:
        if c.secType == "BAG":
            legs = {cl.conId: await self._by_con_id(cl.conId) for cl in c.comboLegs}
            return instrument_from_bag(c, legs)
        if c.secType in ("FUT", "FOP") and not (c.exchange or c.primaryExchange) and c.conId:
            c = await self._by_con_id(c.conId)
        return instrument_from_contract(c)

    # account -------------------------------------------------------------------------

    async def _usd_rates(self) -> dict[str, float]:
        """USD per unit of each currency. Live (ExchangeRate tag, else the Forex quote)
        when possible, remembering the base->USD rate; with FX closed, the last good rate
        (at most FX_STALE_MAX_AGE old) with a warning; else ValueError."""
        values = self._ib.accountValues(self._account)
        _, base = _nav_value(values)
        try:
            rates = usd_per_unit(values)
        except ValueError:
            rates = None
        if rates is None:
            mid = None
            try:
                (t,) = await asyncio.wait_for(
                    self._ib.reqTickersAsync(Forex(f"{base}USD")), _REQ_TIMEOUT_S
                )
                mid = _num(t.midpoint())
            except Exception as e:
                log.warning("no %sUSD quote (%s: %s)", base, type(e).__name__, e)
            if mid is not None and _price(mid) is not None:
                rates = usd_per_unit(values, base_usd=mid)
        if rates is not None:
            self._remember_fx(rates[base])
            return rates
        stale = self._stale_fx(base)
        if stale is None:
            raise ValueError(f"no {base}->USD rate (no ExchangeRate for USD and no FX quote, "
                             "and no recent saved rate)")
        return usd_per_unit(values, base_usd=stale)

    def _remember_fx(self, rate: float) -> None:
        now = datetime.now(UTC)
        self._fx_rate, self._fx_ts = rate, now
        saved = self._fx_saved
        due = (saved is None or now - saved[1] >= timedelta(hours=1)
               or abs(rate / saved[0] - 1) >= 1e-3)
        if self._fx_save is not None and due:  # the store audits each save
            self._fx_saved = (rate, now)
            try:
                self._fx_save(rate, now)
            except Exception:
                log.exception("could not save the FX rate")

    def _stale_fx(self, base: str) -> float | None:
        if self._fx_rate is None or self._fx_ts is None:
            return None
        age = datetime.now(UTC) - self._fx_ts
        if age > FX_STALE_MAX_AGE:
            log.error("saved %s->USD rate is %s old; too stale to use", base, age)
            return None
        log.warning("FX closed: using STALE %s->USD rate %.5f from %s (%s old)",
                    base, self._fx_rate, self._fx_ts.isoformat(timespec="minutes"), age)
        return self._fx_rate

    async def nav_usd(self) -> float:
        values = self._ib.accountValues(self._account)
        nav, base = _nav_value(values)
        return nav * (await self._usd_rates())[base]

    async def open_orders(self) -> list[OpenOrder]:
        trades = await asyncio.wait_for(self._ib.reqAllOpenOrdersAsync(), _REQ_TIMEOUT_S)
        out: list[OpenOrder] = []
        for t in trades:
            if t.orderStatus.status in OrderStatus.DoneStates:
                continue
            ref, kind = _kind_and_ref(t.order.orderRef)
            out.append(OpenOrder(
                order_ref=ref, ib_order_id=int(t.order.orderId),
                instrument=await self._instrument(t.contract), side=t.order.action,
                qty=_num(t.order.totalQuantity) or 0.0, filled=_num(t.orderStatus.filled) or 0.0,
                kind=kind, price=_order_price(t.order),
            ))
        return out

    async def executions(self, since: datetime | None) -> list[FillEvent]:
        """Executions IB still reports (the current day) at or after ``since``."""
        flt = ExecutionFilter()
        if since is not None:
            flt.time = since.astimezone(UTC).strftime("%Y%m%d-%H:%M:%S")  # UTC form
        fills = await asyncio.wait_for(self._ib.reqExecutionsAsync(flt), _REQ_TIMEOUT_S)
        return executions_to_events(fills)

    async def positions(self) -> list[Position]:
        items = [i for i in self._ib.portfolio(self._account) if _num(i.position)]
        if not items:
            return []
        orders = await self.open_orders()
        rates = await self._usd_rates()
        out: list[Position] = []
        for it in items:
            c = it.contract
            if c.secType == "CASH":
                continue  # FX balances are part of NAV, not positions
            try:
                inst = await self._instrument(c)
            except (ValueError, LookupError):
                log.error("cannot map position %s %s; it is not counted", c.secType, c.symbol)
                continue
            cur = c.currency or "USD"
            if cur not in rates:
                raise ValueError(f"no USD rate for position currency {cur} ({c.symbol})")
            fx = rates[cur]
            qty = float(it.position)
            price = _num(it.marketPrice) or 0.0
            mv = (_num(it.marketValue) or 0.0) * fx
            out.append(Position(
                instrument=inst, qty=qty,
                avg_cost=(_num(it.averageCost) or 0.0) / inst.multiplier,
                market_value_usd=mv,
                risk_usd=position_risk_usd(inst, qty, price, orders) * fx
                if inst.kind in _STOP_KINDS else abs(mv),
            ))
        return out

    # market data ---------------------------------------------------------------------

    async def quote(self, inst: Instrument) -> Quote:
        """Spreads: IB's combo quote on live data, else (delayed data has no combo
        quotes) the natural market built from the legs' quotes."""
        if inst.kind == "SPREAD" and self._delayed():
            return await self._spread_from_legs(inst)
        c = await self._contract(inst)
        if inst.kind != "SPREAD":
            return await self._leg_quote(c)
        (t,) = await asyncio.wait_for(self._ib.reqTickersAsync(c), _REQ_TIMEOUT_S)
        q = ticker_to_quote(t)
        if q.mid is None:
            return await self._spread_from_legs(inst)
        return q

    def _delayed(self) -> bool:
        return self._m.mode == "dry_run" or self._m.market_data == "delayed"

    async def _spread_from_legs(self, inst: Instrument) -> Quote:
        legs = []
        for leg, c in zip(inst.legs, spread_leg_contracts(inst), strict=True):
            q = await self._qualify(c)
            legs.append((leg.ratio, await self._leg_quote(q)))
        return spread_quote_from_legs(legs)

    async def _leg_quote(self, c: Contract) -> Quote:
        """A quote, asked again (``_LEG_QUOTE_TRIES`` times, ``_LEG_RETRY_S`` apart)
        while its bid or ask is missing; the last answer if none is complete. Delayed
        data often answers empty right after the open, so single contracts retry too."""
        for i in range(_LEG_QUOTE_TRIES):
            if i:
                await asyncio.sleep(_LEG_RETRY_S)
            (t,) = await asyncio.wait_for(self._ib.reqTickersAsync(c), _REQ_TIMEOUT_S)
            q = ticker_to_quote(t)
            if q.bid is not None and q.ask is not None:
                return q
        log.info("no complete quote for %s after %d tries", c.localSymbol or c.symbol,
                 _LEG_QUOTE_TRIES)
        return q

    async def bars(self, symbol: str, days: int,
                   kind: Literal["STK", "IND"] = "STK") -> pd.DataFrame:
        """Last ``days`` daily TRADES bars (RTH). ``days`` counts bars (trading days).
        ``kind="IND"`` reads an index (exchange from ``INDEX_EXCHANGES``, default CBOE)."""
        if kind == "IND":
            c = await self._qualify(
                Index(symbol, INDEX_EXCHANGES.get(symbol, "CBOE"), "USD"))
        else:
            c = await self._qualify(Stock(symbol, "SMART", "USD"))
        cal = math.ceil(days * 365 / 250) + 10
        duration = f"{cal} D" if cal <= 365 else f"{math.ceil(cal / 365)} Y"
        bars = await asyncio.wait_for(self._ib.reqHistoricalDataAsync(
            c, endDateTime="", durationStr=duration, barSizeSetting="1 day",
            whatToShow="TRADES", useRTH=True,
        ), HIST_TIMEOUT_S)
        return bars_to_frame(bars).tail(days)

    async def _open_interest(self, inst: Instrument) -> int | None:
        if inst.kind == "SPREAD":
            ois = [await self._open_interest(inst.model_copy(update={
                "kind": "OPT" if inst.exchange == "SMART" else "FOP",
                "legs": (leg.model_copy(update={"ratio": 1}),)})) for leg in inst.legs]
            return None if any(o is None for o in ois) else min(ois)  # type: ignore[type-var]
        c = await self._contract(inst)
        t = self._ib.reqMktData(c, "101", snapshot=False)
        field = "callOpenInterest" if inst.legs[0].right == "C" else "putOpenInterest"
        try:
            deadline = asyncio.get_running_loop().time() + _OI_WAIT_S
            while asyncio.get_running_loop().time() < deadline:
                v = _num(getattr(t, field))
                if v is not None and v >= 0:
                    return int(v)
                await asyncio.sleep(0.2)
            return None
        finally:
            self._ib.cancelMktData(c)

    async def liquidity(self, inst: Instrument) -> Liquidity:
        q = await self.quote(inst)
        spread = _spread_pct(q)
        if inst.kind == "STK":
            df = await self.bars(inst.symbol, _ADV_DAYS)
            adv = float(df["volume"].mean()) if len(df) else None
            return Liquidity(adv=adv, spread_pct=spread, open_interest=None)
        if inst.kind == "SPREAD":
            # A combo's bid/ask adds its legs' widths, so judge the widest leg instead.
            widths = []
            for c in spread_leg_contracts(inst):
                widths.append(_spread_pct(await self._leg_quote(await self._qualify(c))))
            spread = None if any(w is None for w in widths) else max(widths)  # type: ignore[type-var]
        if inst.kind in _OPTION_KINDS:
            return Liquidity(adv=None, spread_pct=spread, open_interest=await self._open_interest(inst))
        return Liquidity(adv=None, spread_pct=spread, open_interest=None)

    async def option_chain(self, symbol: str) -> tuple[list[date], list[float]]:
        """Listed expiries and strikes of ``symbol``'s US stock options (SMART), sorted.
        ``([], [])`` if IB lists none."""
        stk = await self._qualify(Stock(symbol, "SMART", "USD"))
        chains = await asyncio.wait_for(
            self._ib.reqSecDefOptParamsAsync(symbol, "", "STK", stk.conId), _REQ_TIMEOUT_S)
        chain = next((ch for ch in chains if ch.exchange == "SMART"), None)
        if chain is None:
            return [], []
        exps = sorted({datetime.strptime(e, "%Y%m%d").date() for e in chain.expirations})
        return exps, sorted({float(k) for k in chain.strikes})

    async def option_strikes(self, symbol: str, expiry: date) -> list[float]:
        """Strikes actually listed for ``symbol``'s calls expiring ``expiry`` (SMART),
        sorted. The chain's strike list is a union over all expiries; this is not."""
        c = Option(symbol, expiry.strftime("%Y%m%d"), right="C", exchange="SMART",
                   currency="USD")
        details = await asyncio.wait_for(self._ib.reqContractDetailsAsync(c),
                                         _REQ_TIMEOUT_S)
        return sorted({float(d.contract.strike) for d in details})

    async def implied_vol(self, symbol: str) -> float | None:
        """IB's implied volatility of ``symbol`` (generic tick 106), in percent; None if
        none arrives within ``_IV_WAIT_S`` (e.g. no data for it)."""
        c = await self._qualify(Stock(symbol, "SMART", "USD"))
        t = self._ib.reqMktData(c, "106", snapshot=False)
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + _IV_WAIT_S
            while True:
                v = _num(getattr(t, "impliedVolatility", None))
                if v is not None and v > 0:
                    return v * 100
                if loop.time() >= deadline:
                    return None
                await asyncio.sleep(0.2)
        finally:
            self._ib.cancelMktData(c)

    # orders --------------------------------------------------------------------------

    def _guard_mode(self, what: str) -> None:
        if self._m.mode == "dry_run":
            raise BrokerModeError(f"{what} called in dry_run mode; nothing is sent to IB")

    def _open_trade(self, ib_order_id: int) -> Trade:
        for t in self._ib.openTrades():
            if t.order.orderId == ib_order_id:
                return t
        raise LookupError(f"no open order {ib_order_id}")

    def _refuse_duplicate(self, raw_ref: str) -> None:
        for t in self._ib.openTrades():
            if t.order.orderRef == raw_ref:
                raise RuntimeError(f"an open order with ref {raw_ref} already exists")

    def _lock(self, key: Any) -> asyncio.Lock:
        """One lock per proposal order_ref (duplicate checks) and one per Instrument
        (anything that reads and replaces that instrument's stops). Order: ref lock
        first, instrument lock last, so there is no lock cycle."""
        return self._locks.setdefault(key, asyncio.Lock())

    async def _holdings(self) -> dict[Instrument, float]:
        """Signed quantity per instrument in the portfolio (agent + owner's manual)."""
        out: dict[Instrument, float] = {}
        for it in self._ib.portfolio(self._account):
            qty = _num(it.position)
            if not qty or it.contract.secType == "CASH":
                continue
            try:
                inst = await self._instrument(it.contract)
            except (ValueError, LookupError):
                continue
            out[inst] = out.get(inst, 0.0) + qty
        return out

    async def _held_qty(self, inst: Instrument) -> float:
        """Whole held position (agent + owner's manual shares) from the portfolio; a
        SPREAD counts the complete spreads across its option legs."""
        held = await self._holdings()
        return held_units(inst, lambda i: held.get(i, 0.0))

    async def _agent_stops(self, inst: Instrument) -> list[OpenOrder]:
        return [o for o in await self.open_orders()
                if o.kind == "stop" and o.instrument == inst and is_agent_ref(o.order_ref)]

    async def _await_cancels(self, trades: list[Trade]) -> None:
        """Wait for every cancel with one shared deadline."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._cancel_timeout_s
        pending = list(trades)
        while pending:
            for t in list(pending):
                st = t.orderStatus
                if (_num(st.filled) or 0) > 0 or t.fills or st.status == OrderStatus.Filled:
                    raise ExitAborted(
                        f"stop {t.order.orderId} filled (partly) while being cancelled; exit "
                        "not sent. The stop may be gone: re-read open orders and re-arm "
                        "with place_stop"
                    )
                if st.status in (OrderStatus.Cancelled, OrderStatus.ApiCancelled):
                    pending.remove(t)
            if not pending:
                return
            if loop.time() >= deadline:
                ids = [t.order.orderId for t in pending]
                raise ExitAborted(
                    f"cancel of stop(s) {ids} not confirmed within {self._cancel_timeout_s:g}s; "
                    "exit not sent. Stop state must be re-checked (re-read open orders, "
                    "re-arm with place_stop if gone)"
                )
            await asyncio.sleep(0.05)

    async def place_entry(self, p: Proposal) -> list[int]:
        self._guard_mode("place_entry")
        async with self._lock(p.order_ref):
            self._refuse_duplicate(role_order_ref(p.order_ref, "entry"))
            c = await self._contract(p.instrument)
            # No await between numbering and sending: see place_exit.
            orders = build_entry_orders(p, self._ib.client.getReqId)
            for o in orders:
                self._ib.placeOrder(c, o)
        log.info("placed entry %s: %s", p.order_ref, [o.orderId for o in orders])
        return [o.orderId for o in orders]

    async def place_exit(self, p: Proposal) -> list[int]:
        """See ``Broker.place_exit``: [exit_id] or [exit_id, new_stop_id]."""
        self._guard_mode("place_exit")
        if p.kind == "trim" and not TRIMS_ENABLED:
            raise ExitAborted("trims disabled until OCA reduce semantics are verified on paper")
        async with self._lock(p.order_ref), self._lock(p.instrument):
            self._refuse_duplicate(role_order_ref(p.order_ref, "exit"))
            c = await self._contract(p.instrument)
            stops = await self._agent_stops(p.instrument)
            if not stops:
                # Last guard: never open, flip or oversize a position (the executor sizes
                # to the agent's holding; this checks the account as a whole).
                held = await self._held_qty(p.instrument)
                if held == 0 or p.side != ("SELL" if held > 0 else "BUY") or p.qty > abs(held):
                    raise ExitAborted(f"{p.side} {p.qty} does not reduce the {held:g} held in "
                                      f"{p.instrument.symbol}; exit not sent")
                order = build_exit_order(p, self._ib.client.getReqId)
                self._ib.placeOrder(c, order)
                log.info("placed exit %s: %s (no working stop)", p.order_ref, order.orderId)
                return [order.orderId]
            if any(s.filled > 0 for s in stops):
                raise ExitAborted("working stop already has fills; exit not sent")
            prices = {s.price for s in stops}
            if len(prices) != 1 or None in prices:
                raise ExitAborted(f"working stops disagree on price {sorted(map(str, prices))}")
            held = await self._held_qty(p.instrument)
            # Agent coverage only: never protect (or sell) the owner's manual shares, and
            # never trust a lagging portfolio beyond what our stops covered.
            covered = min(abs(held), sum(s.qty - s.filled for s in stops))
            try:
                exit_o, stop_o = build_protected_exit(
                    p, stops[0].order_ref, stops[0].price,  # type: ignore[arg-type]
                    math.copysign(covered, held), lambda: 0,  # numbered when sent
                )
            except ValueError as e:
                raise ExitAborted(str(e)) from e
            trades = [self._open_trade(s.ib_order_id) for s in stops]
            for t in trades:
                self._ib.cancelOrder(t.order)
            await self._await_cancels(trades)
            # IB rejects an order id lower than one already sent (Error 103), so number
            # each order as it goes out, not before the cancel wait.
            try:
                stop_o.orderId = self._ib.client.getReqId()
                self._ib.placeOrder(c, stop_o)
            except Exception as e:
                raise ExitAborted(
                    f"stop cancelled but its replacement failed ({e}); position "
                    f"{p.instrument.symbol} is UNPROTECTED: re-arm with place_stop"
                ) from e
            try:
                exit_o.orderId = self._ib.client.getReqId()
                self._ib.placeOrder(c, exit_o)
            except Exception as e:
                raise ExitAborted(
                    f"replacement stop {stop_o.orderId} is working but the exit failed ({e})"
                ) from e
        log.info("placed exit %s: %s with OCA stop %s", p.order_ref, exit_o.orderId, stop_o.orderId)
        return [exit_o.orderId, stop_o.orderId]

    async def place_stop(self, entry_order_ref: str, instrument: Instrument, qty: int,
                         stop_price: float, *, agent_qty: int | None = None,
                         role: StopRole = "stop") -> int:
        """Refuses a qty above ``stop_room`` (the same definition the executor uses):
        the caller's agent quantity (capped at the held position) minus the live agent
        stop cover on that side."""
        self._guard_mode("place_stop")
        if instrument.kind not in _PLACE_STOP_KINDS:
            raise ValueError(f"no broker stops for {instrument.kind}")
        async with self._lock(entry_order_ref), self._lock(instrument):
            self._refuse_duplicate(stop_order_ref(entry_order_ref, role))
            held = await self._held_qty(instrument)
            if held == 0:
                raise LookupError(f"no {instrument.symbol} position to protect")
            side = "SELL" if held > 0 else "BUY"
            cap = abs(held) if agent_qty is None else min(abs(agent_qty), abs(held))
            room = stop_room(cap, await self._agent_stops(instrument), instrument, side)
            if qty > room:
                raise ValueError(f"stop qty {qty} exceeds uncovered agent qty {max(room, 0):g}")
            c = await self._contract(instrument)
            order = build_stop_order(entry_order_ref, side, qty, stop_price,
                                     self._ib.client.getReqId, role)
            self._ib.placeOrder(c, order)
        log.info("placed stop %s (%s): %s", entry_order_ref, role, order.orderId)
        return order.orderId

    async def cancel(self, ib_order_id: int) -> None:
        self._guard_mode("cancel")
        t = self._open_trade(ib_order_id)
        if not is_agent_ref(t.order.orderRef):
            raise PermissionError(f"order {ib_order_id} is the owner's manual order; not touched")
        self._ib.cancelOrder(t.order)

    async def modify_stop_qty(self, ib_order_id: int, qty: int) -> None:
        self._guard_mode("modify_stop_qty")
        if qty <= 0:
            raise ValueError("stop qty must be positive; cancel the stop instead")
        t = self._open_trade(ib_order_id)
        parsed = parse_order_ref(t.order.orderRef)
        if not parsed or parsed[1] != "stop":
            raise PermissionError(f"order {ib_order_id} is not an agent stop")
        t.order.totalQuantity = qty
        self._ib.placeOrder(t.contract, t.order)
