"""Unit tests for the ib_async adapter. Pure helpers plus IBBroker against a stub IB;
no network, no gateway."""

import math
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest
from ib_async import (
    AccountValue,
    CommissionReport,
    Execution,
    Fill,
    Forex,
    Future,
    Option,
    StopOrder,
    Order,
    OrderStatus,
    Stock,
    Ticker,
    Trade,
)

from pm_agent.broker.base import (
    AccountSafetyError,
    BrokerModeError,
    OpenOrder,
    check_account,
    parse_order_ref,
    role_order_ref,
)
from pm_agent.broker.ib import (
    IBBroker,
    bars_to_frame,
    build_entry_orders,
    build_exit_order,
    fill_to_event,
    instrument_from_bag,
    instrument_from_contract,
    nav_from_account_values,
    position_risk_usd,
    spread_leg_contracts,
    spread_quote_from_legs,
    ticker_to_quote,
    to_contract,
    usd_per_unit,
)
from pm_agent.config import Mandate
from pm_agent.models import Instrument, OptionLeg, Proposal, Quote

NOW = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
EXP = date(2027, 1, 15)
CALL = OptionLeg(right="C", strike=100, expiry=EXP, ratio=1)
SHORT_CALL = OptionLeg(right="C", strike=110, expiry=EXP, ratio=-1)
STK = Instrument(kind="STK", symbol="AAPL")
OPT = Instrument(kind="OPT", symbol="AAPL", multiplier=100, legs=(CALL,))
SPREAD = Instrument(kind="SPREAD", symbol="AAPL", multiplier=100, legs=(CALL, SHORT_CALL))
MES = Instrument(kind="FUT", symbol="MES", multiplier=5, exchange="CME", expiry=date(2027, 3, 19))
MES_CALL = Instrument(
    kind="FOP", symbol="MES", multiplier=5, exchange="CME",
    legs=(OptionLeg(right="C", strike=6000, expiry=date(2027, 3, 19), ratio=1),),
)


def prop(**kw) -> Proposal:
    base = dict(
        id="abc", created_at=NOW, kind="entry", instrument=STK, side="BUY", qty=10,
        limit_price=100.0, stop_price=95.0, max_loss_usd=50.0, exposure_usd=1000.0,
        memo=None, verdict=None, regime="neutral",
    )
    base.update(kw)
    return Proposal(**base)


def ids():
    n = iter(range(1, 1000))
    return lambda: next(n)


# --- NAV / FX ---------------------------------------------------------------------------

def av(tag, value, currency, account="DU1"):
    return AccountValue(account=account, tag=tag, value=str(value), currency=currency, modelCode="")


def test_nav_usd_converts_from_base():
    # Source: Forex("EURUSD") midpoint 1.087 (USD per EUR), the fallback when the
    # account values carry no ExchangeRate for USD.
    values = [av("NetLiquidation", "4600", "EUR"), av("ExchangeRate", "1.00", "EUR")]
    assert nav_from_account_values(values, base_usd=1.087) == pytest.approx(5000.2)


def test_nav_usd_from_exchange_rate_tag():
    # IB's ExchangeRate for currency X = units of base per 1 X. EUR base, USD -> 1/1.087.
    values = [av("NetLiquidation", "4600", "EUR"), av("ExchangeRate", str(1 / 1.087), "USD")]
    assert nav_from_account_values(values) == pytest.approx(5000.2)


def test_nav_usd_usd_base_passthrough():
    assert nav_from_account_values([av("NetLiquidation", "5000", "USD")]) == 5000.0


def test_nav_usd_raises_without_rate():
    with pytest.raises(ValueError):
        nav_from_account_values([av("NetLiquidation", "4600", "EUR")])
    with pytest.raises(ValueError):
        nav_from_account_values([av("ExchangeRate", "1", "USD")])


def test_usd_per_unit_from_tags():
    values = [
        av("NetLiquidation", "4600", "EUR"),
        av("ExchangeRate", "1.00", "EUR"),
        av("ExchangeRate", str(1 / 1.087), "USD"),
        av("ExchangeRate", "1.17", "GBP"),
    ]
    r = usd_per_unit(values)
    assert r["USD"] == pytest.approx(1.0)
    assert r["EUR"] == pytest.approx(1.087)
    assert r["GBP"] == pytest.approx(1.17 * 1.087)


# --- orders -----------------------------------------------------------------------------

def test_build_bracket_stock():
    parent, child = build_entry_orders(prop(), ids())
    assert (parent.orderType, parent.action, float(parent.totalQuantity)) == ("LMT", "BUY", 10)
    assert float(parent.lmtPrice) == 100.0 and parent.tif == "DAY" and parent.transmit is False
    assert (child.orderType, child.action, float(child.totalQuantity)) == ("STP", "SELL", 10)
    assert float(child.auxPrice) == 95.0 and child.tif == "GTC" and child.transmit is True
    assert child.parentId == parent.orderId and parent.orderId != child.orderId
    # Same proposal ref; the role suffix distinguishes the stop.
    assert parent.orderRef == "pm-abc" and child.orderRef == "pm-abc:stop"
    assert parse_order_ref(parent.orderRef) == ("pm-abc", "entry")
    assert parse_order_ref(child.orderRef) == ("pm-abc", "stop")


def test_build_entry_without_stop_transmits():
    (only,) = build_entry_orders(prop(instrument=OPT, stop_price=None, qty=1, limit_price=2.5), ids())
    assert only.transmit is True and only.orderType == "LMT" and only.parentId == 0


def test_build_entry_option_ignores_stop():
    # Options never get a broker stop (max loss is the premium).
    orders = build_entry_orders(prop(instrument=OPT, stop_price=1.0, qty=1, limit_price=2.5), ids())
    assert len(orders) == 1 and orders[0].transmit is True


def test_build_bracket_short_future_stop_buys():
    _, child = build_entry_orders(
        prop(instrument=MES, side="SELL", qty=1, limit_price=6000, stop_price=6050), ids()
    )
    assert child.action == "BUY" and float(child.auxPrice) == 6050


def test_build_exit_order():
    o = build_exit_order(prop(kind="exit", side="SELL", stop_price=None, limit_price=101), ids())
    assert (o.orderType, o.action, o.tif, o.transmit) == ("LMT", "SELL", "DAY", True)
    assert o.orderRef == "pm-abc:exit"


def test_build_entry_rejects_wrong_kind():
    with pytest.raises(ValueError):
        build_entry_orders(prop(kind="exit"), ids())
    with pytest.raises(ValueError):
        build_exit_order(prop(kind="entry"), ids())


def test_build_spread_bag():
    legs = spread_leg_contracts(SPREAD)
    assert [(c.secType, c.strike, c.right) for c in legs] == [("OPT", 100, "C"), ("OPT", 110, "C")]
    bag = to_contract(SPREAD, leg_con_ids=[11, 22])
    assert bag.secType == "BAG" and bag.symbol == "AAPL"
    assert [(leg.conId, leg.action, leg.ratio) for leg in bag.comboLegs] == [
        (11, "BUY", 1), (22, "SELL", 1)
    ]
    (order,) = build_entry_orders(
        prop(instrument=SPREAD, qty=1, limit_price=3.2, stop_price=None), ids()
    )
    assert order.orderType == "LMT" and order.action == "BUY" and float(order.lmtPrice) == 3.2


def test_spread_contract_needs_con_ids():
    with pytest.raises(ValueError):
        to_contract(SPREAD)


def test_order_ref_roles():
    assert role_order_ref("pm-x", "entry") == "pm-x"
    assert role_order_ref("pm-x", "stop") == "pm-x:stop"
    assert role_order_ref("pm-x", "exit") == "pm-x:exit"
    assert parse_order_ref("pm-x:exit") == ("pm-x", "exit")
    assert parse_order_ref("my manual order") is None
    assert parse_order_ref("") is None
    assert parse_order_ref(None) is None
    assert parse_order_ref("pm-x:bogus") is None


# --- quotes / bars ----------------------------------------------------------------------

def test_quote_none_when_no_data():
    t = Ticker(contract=Stock("AAPL", "SMART", "USD"))
    t.bid, t.ask, t.last = math.nan, math.nan, math.nan
    q = ticker_to_quote(t, now=NOW)
    assert (q.bid, q.ask, q.last) == (None, None, None) and q.mid is None and q.ts == NOW
    t.bid, t.ask, t.last = -1, None, -1  # ib_async default empty price is -1
    q = ticker_to_quote(t, now=NOW)
    assert (q.bid, q.ask, q.last) == (None, None, None)


def test_quote_with_data():
    t = Ticker(contract=Stock("AAPL", "SMART", "USD"), time=NOW)
    t.bid, t.ask, t.last = 99.9, 100.1, 100.0
    q = ticker_to_quote(t)
    assert (q.bid, q.ask, q.last) == (99.9, 100.1, 100.0) and q.ts == NOW


def test_bars_to_frame():
    bars = [
        SimpleNamespace(date=date(2026, 12, d), open=Decimal(1), high=Decimal(2),
                        low=Decimal("0.5"), close=Decimal("1.5"), volume=Decimal(1000))
        for d in (1, 2, 3)
    ]
    df = bars_to_frame(bars)
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert str(df.index.dtype).startswith("datetime64") and len(df) == 3
    assert df["close"].iloc[-1] == 1.5 and df["volume"].dtype == float


# --- instruments ------------------------------------------------------------------------

@pytest.mark.parametrize("inst", [STK, OPT, MES, MES_CALL], ids=["STK", "OPT", "FUT", "FOP"])
def test_instrument_contract_round_trip(inst):
    assert instrument_from_contract(to_contract(inst)) == inst


def test_instrument_from_position_contracts_normalizes():
    # What IB reports for positions: primary exchange, multiplier blank for stock.
    c = Stock("AAPL", "NASDAQ", "USD")
    c.conId, c.primaryExchange = 265598, "NASDAQ"
    assert instrument_from_contract(c) == STK
    o = Option("AAPL", "20270115", 100, "C", "AMEX", multiplier="100", currency="USD")
    assert instrument_from_contract(o) == OPT
    f = Future("MES", "20270319", "CME", multiplier="5", currency="USD")
    assert instrument_from_contract(f) == MES
    assert isinstance(instrument_from_contract(c).multiplier, float)


def test_instrument_from_contract_rejects_unknown():
    with pytest.raises(ValueError):
        instrument_from_contract(Forex("EURUSD"))


def test_instrument_from_bag():
    legs = {11: Option("AAPL", "20270115", 100, "C", "SMART", multiplier="100", currency="USD"),
            22: Option("AAPL", "20270115", 110, "C", "SMART", multiplier="100", currency="USD")}
    bag = to_contract(SPREAD, leg_con_ids=[11, 22])
    assert instrument_from_bag(bag, legs) == SPREAD


# --- risk of held positions -------------------------------------------------------------

def stop(inst, qty, price, side="SELL", filled=0.0):
    return OpenOrder(order_ref="pm-a", ib_order_id=7, instrument=inst, side=side, qty=qty,
                     filled=filled, kind="stop", price=price)


def test_position_risk_uses_stop_distance():
    # 10 shares at 100, stop 95 -> 50
    assert position_risk_usd(STK, 10, 100.0, [stop(STK, 10, 95.0)]) == pytest.approx(50.0)
    # futures: 1 MES at 6000, stop 5980, x5 -> 100
    assert position_risk_usd(MES, 1, 6000.0, [stop(MES, 1, 5980.0)]) == pytest.approx(100.0)
    # short future, buy stop above
    assert position_risk_usd(MES, -1, 6000.0, [stop(MES, 1, 6020.0, side="BUY")]) == pytest.approx(100.0)


def test_position_risk_without_stop_is_market_value():
    assert position_risk_usd(STK, 10, 100.0, []) == pytest.approx(1000.0)
    other = Instrument(kind="STK", symbol="MSFT")
    assert position_risk_usd(STK, 10, 100.0, [stop(other, 10, 95.0)]) == pytest.approx(1000.0)


def test_position_risk_partial_stop_cover():
    # stop covers 6 of 10 -> 6*5 + 4*100
    assert position_risk_usd(STK, 10, 100.0, [stop(STK, 6, 95.0)]) == pytest.approx(430.0)


def test_position_risk_option_is_market_value():
    assert position_risk_usd(OPT, 2, 2.5, []) == pytest.approx(500.0)


# --- fills ------------------------------------------------------------------------------

def test_fill_to_event():
    ex = Execution(execId="e1", time=NOW, shares=Decimal(4), price=Decimal("100.05"),
                   orderId=5, cumQty=Decimal(6), orderRef="pm-abc:stop")
    f = Fill(contract=Stock("AAPL", "SMART", "USD"), execution=ex,
             commissionReport=CommissionReport(), time=NOW)
    ev = fill_to_event(f)
    assert (ev.order_ref, ev.ib_order_id, ev.qty, ev.cum_qty, ev.price, ev.kind) == (
        "pm-abc", 5, 4.0, 6.0, 100.05, "stop"
    )
    assert ev.ts.tzinfo is not None


# --- account safety & mode guards (IBBroker against a stub IB) --------------------------

class StubIB:
    def __init__(self, accounts=("DU123",)):
        self._accounts = list(accounts)
        self.connected = False
        self.disconnected = False
        self.data_type = None
        self.placed = []
        self.execDetailsEvent = _Ev()
        self.orderStatusEvent = _Ev()
        self.disconnectedEvent = _Ev()
        self.errorEvent = _Ev()

    async def connectAsync(self, host, port, clientId, **kw):
        self.connected = True
        return self

    def managedAccounts(self):
        return self._accounts

    def isConnected(self):
        return self.connected and not self.disconnected

    def disconnect(self):
        self.disconnected = True

    def reqMarketDataType(self, t):
        self.data_type = t

    def placeOrder(self, contract, order):
        self.placed.append((contract, order))


class _Ev:
    def __init__(self):
        self.handlers = []

    def __iadd__(self, h):
        self.handlers.append(h)
        return self


def test_refuses_non_paper_when_live_disabled():
    with pytest.raises(AccountSafetyError):
        check_account("U123", Mandate(live_trading=False))
    check_account("DU123", Mandate(live_trading=False))


async def test_connect_refuses_live_account_and_disconnects():
    ib = StubIB(accounts=["U123"])
    broker = IBBroker(Mandate(mode="paper", live_trading=False), ib=ib)
    with pytest.raises(AccountSafetyError):
        await broker.connect()
    assert ib.disconnected


async def test_connect_paper_ok_sets_realtime_data():
    ib = StubIB()
    broker = IBBroker(Mandate(mode="paper"), ib=ib)
    assert await broker.connect() == "DU123"
    assert ib.data_type == 1 and broker.is_connected()


async def test_connect_dry_run_uses_delayed_data():
    ib = StubIB()
    await IBBroker(Mandate(mode="dry_run"), ib=ib).connect()
    assert ib.data_type == 3


async def test_connect_paper_with_delayed_market_data_uses_delayed_data():
    ib = StubIB()
    await IBBroker(Mandate(mode="paper", market_data="delayed"), ib=ib).connect()
    assert ib.data_type == 3


def test_live_mode_requires_live_trading():
    with pytest.raises(AccountSafetyError):
        check_account("U123", Mandate(mode="live", live_trading=False))
    with pytest.raises(AccountSafetyError):
        check_account("DU123", Mandate(mode="live", live_trading=False))
    check_account("U123", Mandate(mode="live", live_trading=True))


def test_paper_mode_requires_paper_account():
    with pytest.raises(AccountSafetyError):
        check_account("U123", Mandate(mode="paper", live_trading=True))


def test_connect_refuses_multiple_or_no_accounts():
    with pytest.raises(AccountSafetyError):
        check_account("", Mandate())


async def test_dry_run_refuses_to_place():
    ib = StubIB()
    broker = IBBroker(Mandate(mode="dry_run"), ib=ib)
    with pytest.raises(BrokerModeError):
        await broker.place_entry(prop())
    with pytest.raises(BrokerModeError):
        await broker.place_exit(prop(kind="exit", side="SELL"))
    with pytest.raises(BrokerModeError):
        await broker.modify_stop_qty(1, 5)
    assert ib.placed == []


async def test_fill_callback_receives_event():
    ib = StubIB()
    broker = IBBroker(Mandate(), ib=ib)
    got = []

    async def cb(ev):
        got.append(ev)

    broker.on_fill(cb)
    ex = Execution(execId="e1", time=NOW, shares=Decimal(10), price=Decimal(100),
                   orderId=5, cumQty=Decimal(10), orderRef="pm-abc")
    fill = Fill(contract=Stock("AAPL", "SMART", "USD"), execution=ex,
                commissionReport=CommissionReport(), time=NOW)
    trade = Trade(contract=fill.contract, order=Order(orderId=5, orderRef="pm-abc"),
                  orderStatus=OrderStatus(orderId=5))
    for h in ib.execDetailsEvent.handlers:
        h(trade, fill)
    await broker.drain()
    assert [(e.order_ref, e.kind, e.qty) for e in got] == [("pm-abc", "entry", 10.0)]


async def test_disconnect_callback():
    ib = StubIB()
    broker = IBBroker(Mandate(), ib=ib)
    hits = []

    async def cb():
        hits.append(1)

    broker.on_disconnect(cb)
    for h in ib.disconnectedEvent.handlers:
        h()
    await broker.drain()
    assert hits == [1]



async def test_combo_fill_emitted_once_from_bag_execution():
    ib = StubIB()
    broker = IBBroker(Mandate(), ib=ib)
    got = []

    async def cb(ev):
        got.append(ev)

    broker.on_fill(cb)
    bag = to_contract(SPREAD, leg_con_ids=[11, 22])
    trade = Trade(contract=bag, order=Order(orderId=9, orderRef="pm-s"),
                  orderStatus=OrderStatus(orderId=9))

    def fill(contract, price, eid):
        ex = Execution(execId=eid, time=NOW, shares=Decimal(1), price=Decimal(price),
                       orderId=9, cumQty=Decimal(1), orderRef="pm-s")
        return Fill(contract=contract, execution=ex, commissionReport=CommissionReport(), time=NOW)

    leg1 = Option("AAPL", "20270115", 100, "C", "SMART", multiplier="100", currency="USD")
    leg2 = Option("AAPL", "20270115", 110, "C", "SMART", multiplier="100", currency="USD")
    for f in (fill(leg1, "5.0", "a"), fill(leg2, "1.8", "b"), fill(bag, "3.2", "c")):
        for h in ib.execDetailsEvent.handlers:
            h(trade, f)
    await broker.drain()
    assert [(e.order_ref, e.price, e.qty) for e in got] == [("pm-s", 3.2, 1.0)]


# --- C1: protected exits (OCA), I4: place_stop, per-ref lock ----------------------------

from ib_async import PortfolioItem  # noqa: E402

from pm_agent.broker.base import ExitAborted  # noqa: E402
from pm_agent.broker.ib import OCA_REDUCE_WITH_BLOCK, build_protected_exit, build_stop_order  # noqa: E402


def test_build_protected_exit_shares_oca_group():
    exit_o, stop_o = build_protected_exit(
        prop(id="x1", kind="exit", side="SELL", qty=10, stop_price=None, limit_price=101),
        "pm-abc", 95.0, 10, ids(),
    )
    assert exit_o.ocaGroup == stop_o.ocaGroup == "oca-x1"
    assert exit_o.ocaType == stop_o.ocaType == OCA_REDUCE_WITH_BLOCK == 2
    assert (exit_o.orderType, exit_o.tif, exit_o.orderRef) == ("LMT", "DAY", "pm-x1:exit")
    assert (stop_o.orderType, stop_o.tif, stop_o.orderRef, stop_o.action) == (
        "STP", "GTC", "pm-abc:stop", "SELL")
    assert float(stop_o.totalQuantity) == 10 and float(stop_o.auxPrice) == 95.0
    assert exit_o.transmit and stop_o.transmit


def test_build_protected_trim_keeps_full_stop_qty():
    _, stop_o = build_protected_exit(
        prop(id="t1", kind="trim", side="SELL", qty=4, stop_price=None), "pm-abc", 95.0, 10, ids()
    )
    assert float(stop_o.totalQuantity) == 10


def test_build_protected_exit_validates():
    p = prop(id="x1", kind="exit", side="SELL", qty=10, stop_price=None)
    with pytest.raises(ValueError):
        build_protected_exit(p, "pm-abc", 95.0, 5, ids())  # oversell
    with pytest.raises(ValueError):
        build_protected_exit(p, "pm-abc", 95.0, -10, ids())  # wrong side
    with pytest.raises(ValueError):
        build_stop_order("pm-abc:stop", "SELL", 1, 95.0, ids())  # not an entry ref


class OrderStub(StubIB):
    """StubIB with open trades, a portfolio and scriptable cancel behaviour."""

    def __init__(self, cancel="confirm"):
        super().__init__()
        self.connected = True
        self.cancel_mode = cancel  # "confirm" | "never" | "fill"
        self.trades = []
        self.items = []
        self.cancelled = []
        n = iter(range(100, 1000))
        self.client = SimpleNamespace(getReqId=lambda: next(n))

    async def qualifyContractsAsync(self, c):
        import asyncio

        await asyncio.sleep(0)  # yield like a real round trip
        c.conId = c.conId or 1
        return [c]

    def portfolio(self, account=""):
        return self.items

    def openTrades(self):
        return [t for t in self.trades if t.orderStatus.status not in OrderStatus.DoneStates]

    async def reqAllOpenOrdersAsync(self):
        return self.openTrades()

    def placeOrder(self, contract, order):
        super().placeOrder(contract, order)
        # IB rejects a new order whose id is not above every id already sent (Error 103);
        # it does not raise, the order just comes back cancelled.
        known = {t.order.orderId for t in self.trades}
        stale = order.orderId not in known and order.orderId <= max(known, default=0)
        t = Trade(contract=contract, order=order,
                  orderStatus=OrderStatus(orderId=order.orderId,
                                          status="Cancelled" if stale else "Submitted"))
        self.trades.append(t)
        return t

    def cancelOrder(self, order):
        self.cancelled.append(order.orderId)
        t = next(t for t in self.trades if t.order.orderId == order.orderId)
        if self.cancel_mode == "confirm":
            t.orderStatus.status = "Cancelled"
        elif self.cancel_mode == "fill":
            t.orderStatus.status, t.orderStatus.filled = "Filled", 10
        return t


def held(ib, qty=10, price=100.0):
    ib.items.append(PortfolioItem(contract=Stock("AAPL", "NASDAQ", "USD"), position=qty,
                                  marketPrice=price, marketValue=qty * price,
                                  averageCost=price, account="DU123"))


def working_stop(ib, oid=7, qty=10, price=95.0, filled=0):
    t = Trade(contract=Stock("AAPL", "SMART", "USD"),
              order=StopOrder("SELL", qty, price, orderId=oid, orderRef="pm-abc:stop", tif="GTC"),
              orderStatus=OrderStatus(orderId=oid, status="Submitted", filled=filled))
    ib.trades.append(t)
    return t


EXIT = dict(id="x1", kind="exit", side="SELL", qty=10, stop_price=None, limit_price=101.0)


async def test_dry_run_refuses_to_cancel_even_an_agent_order():
    ib = OrderStub()
    working_stop(ib)  # an agent order left open from an earlier paper run
    broker = IBBroker(Mandate(mode="dry_run"), ib=ib)
    with pytest.raises(BrokerModeError):
        await broker.cancel(7)
    assert ib.cancelled == []


async def test_place_exit_cancels_stop_then_sends_oca_pair():
    ib = OrderStub()
    held(ib)
    working_stop(ib)
    broker = IBBroker(Mandate(), ib=ib, cancel_timeout_s=0.2)
    exit_id, stop_id = await broker.place_exit(prop(**EXIT))
    assert ib.cancelled == [7]
    (_, stop_o), (_, exit_o) = ib.placed
    assert (stop_o.orderId, exit_o.orderId) == (stop_id, exit_id)
    assert stop_o.orderRef == "pm-abc:stop" and exit_o.orderRef == "pm-x1:exit"
    assert stop_o.ocaGroup == exit_o.ocaGroup == "oca-x1" and stop_o.ocaType == exit_o.ocaType == 2


def rejected(ib):
    """Refs of orders the stub refused for a stale order id."""
    return [t.order.orderRef for t in ib.trades
            if t.order.orderRef != "pm-abc:stop" and t.orderStatus.status == "Cancelled"]


async def test_place_exit_sends_order_ids_in_increasing_order():
    """IB Error 103 on 2026-12-24: the exit was numbered before the stop but sent after it."""
    ib = OrderStub()
    held(ib)
    working_stop(ib)
    await IBBroker(Mandate(), ib=ib, cancel_timeout_s=0.2).place_exit(prop(**EXIT))
    ids_sent = [o.orderId for _, o in ib.placed]
    assert ids_sent == sorted(ids_sent)
    assert [t.orderStatus.status for t in ib.trades[1:]] == ["Submitted", "Submitted"]


async def test_order_placed_during_stop_cancel_does_not_stale_the_exit_ids():
    import asyncio

    ib = OrderStub(cancel="never")
    held(ib)
    stop = working_stop(ib)
    broker = IBBroker(Mandate(), ib=ib, cancel_timeout_s=1.0)
    task = asyncio.create_task(broker.place_exit(prop(**EXIT)))
    while not ib.cancelled:
        await asyncio.sleep(0.01)
    await broker.place_entry(prop(id="other", instrument=Instrument(kind="STK", symbol="MSFT")))
    stop.orderStatus.status = "Cancelled"  # IB confirms the cancel afterwards
    await task
    assert rejected(ib) == []


class SlowQualifyStub(OrderStub):
    async def qualifyContractsAsync(self, c):
        import asyncio

        if c.symbol == "AAPL":
            await asyncio.sleep(0.05)
        return await super().qualifyContractsAsync(c)


@pytest.mark.parametrize("path", ["entry", "stop"])
async def test_slow_contract_lookup_does_not_stale_order_ids(path):
    import asyncio

    ib = SlowQualifyStub()
    held(ib)
    broker = IBBroker(Mandate(), ib=ib)
    slow = (broker.place_entry(prop()) if path == "entry"
            else broker.place_stop("pm-abc", STK, 10, 95.0))
    fast = broker.place_entry(prop(id="other", instrument=Instrument(kind="STK", symbol="MSFT")))
    await asyncio.gather(slow, fast)
    assert [t.orderStatus.status for t in ib.trades] == ["Submitted"] * len(ib.trades)


async def test_place_exit_aborts_when_cancel_not_confirmed():
    ib = OrderStub(cancel="never")
    held(ib)
    working_stop(ib)
    broker = IBBroker(Mandate(), ib=ib, cancel_timeout_s=0.2)
    with pytest.raises(ExitAborted, match="not confirmed"):
        await broker.place_exit(prop(**EXIT))
    assert ib.placed == []


async def test_place_exit_aborts_when_stop_fills_during_cancel():
    ib = OrderStub(cancel="fill")
    held(ib)
    working_stop(ib)
    with pytest.raises(ExitAborted, match="re-arm"):
        await IBBroker(Mandate(), ib=ib, cancel_timeout_s=0.2).place_exit(prop(**EXIT))
    assert ib.placed == []


async def test_place_exit_aborts_when_stop_already_filled():
    ib = OrderStub()
    held(ib)
    working_stop(ib, filled=3)
    with pytest.raises(ExitAborted):
        await IBBroker(Mandate(), ib=ib, cancel_timeout_s=0.2).place_exit(prop(**EXIT))
    assert ib.placed == [] and ib.cancelled == []


async def test_place_exit_aborts_on_oversell_without_cancelling():
    ib = OrderStub()
    held(ib, qty=5)
    working_stop(ib, qty=5)
    with pytest.raises(ExitAborted):
        await IBBroker(Mandate(), ib=ib).place_exit(prop(**EXIT))
    assert ib.placed == [] and ib.cancelled == []


def held_option(ib, strike=100, qty=1.0):
    c = Option("AAPL", "20270115", strike, "C", "SMART", multiplier="100", currency="USD")
    ib.items.append(PortfolioItem(contract=c, position=qty, marketPrice=2.0,
                                  marketValue=qty * 200.0, averageCost=200.0,
                                  account="DU123"))


async def test_place_exit_without_stop_sends_only_exit():
    ib = OrderStub()
    held_option(ib)  # final review I3: the no-stop branch now checks the held position
    (exit_id,) = await IBBroker(Mandate(), ib=ib).place_exit(
        prop(**{**EXIT, "instrument": OPT, "qty": 1}))
    ((_, o),) = ib.placed
    assert o.orderId == exit_id and o.ocaGroup == ""


async def test_place_stop_rearms_opposite_side():
    ib = OrderStub()
    held(ib, qty=6)
    oid = await IBBroker(Mandate(), ib=ib).place_stop("pm-abc", STK, 6, 95.0)
    ((_, o),) = ib.placed
    assert (o.orderId, o.action, o.orderType, o.tif, o.orderRef) == (
        oid, "SELL", "STP", "GTC", "pm-abc:stop")
    assert float(o.totalQuantity) == 6 and float(o.auxPrice) == 95.0


async def test_place_stop_guards():
    ib = OrderStub()
    held(ib, qty=6)
    broker = IBBroker(Mandate(), ib=ib)
    with pytest.raises(ValueError):
        await broker.place_stop("pm-abc", STK, 7, 95.0)  # more than held
    with pytest.raises(LookupError):
        await broker.place_stop("pm-zzz", Instrument(kind="STK", symbol="MSFT"), 1, 95.0)
    await broker.place_stop("pm-abc", STK, 6, 95.0)
    with pytest.raises(RuntimeError):
        await broker.place_stop("pm-abc", STK, 6, 95.0)  # one stop per entry at a time
    with pytest.raises(BrokerModeError):
        await IBBroker(Mandate(mode="dry_run"), ib=ib).place_stop("pm-abc", STK, 6, 95.0)


async def test_concurrent_place_entry_same_ref_places_once():
    import asyncio

    ib = OrderStub()
    broker = IBBroker(Mandate(), ib=ib)
    results = await asyncio.gather(broker.place_entry(prop()), broker.place_entry(prop()),
                                   return_exceptions=True)
    assert sum(isinstance(r, RuntimeError) for r in results) == 1
    assert len(ib.placed) == 2  # one parent + its stop


# --- fix round 2: agent coverage, trims off, unprotected window, shared deadline --------

async def test_replacement_stop_covers_agent_qty_not_manual_shares():
    ib = OrderStub()
    held(ib, qty=15)  # 10 agent + 5 the owner bought by hand
    working_stop(ib, qty=10)
    await IBBroker(Mandate(), ib=ib, cancel_timeout_s=0.2).place_exit(prop(**EXIT))
    (_, stop_o), _ = ib.placed
    assert float(stop_o.totalQuantity) == 10


async def test_exit_oversell_checked_against_agent_coverage():
    ib = OrderStub()
    held(ib, qty=15)
    working_stop(ib, qty=10)
    with pytest.raises(ExitAborted):
        await IBBroker(Mandate(), ib=ib).place_exit(prop(**{**EXIT, "qty": 15}))
    assert ib.placed == [] and ib.cancelled == []


async def test_replacement_stop_capped_by_lagging_portfolio():
    ib = OrderStub()
    held(ib, qty=6)  # portfolio not yet updated / smaller than the stop
    working_stop(ib, qty=10)
    await IBBroker(Mandate(), ib=ib, cancel_timeout_s=0.2).place_exit(prop(**{**EXIT, "qty": 6}))
    (_, stop_o), _ = ib.placed
    assert float(stop_o.totalQuantity) == 6


async def test_place_stop_capped_by_other_agent_stops():
    ib = OrderStub()
    held(ib, qty=15)
    working_stop(ib, qty=10)
    broker = IBBroker(Mandate(), ib=ib)
    with pytest.raises(ValueError):
        await broker.place_stop("pm-other", STK, 6, 95.0)
    await broker.place_stop("pm-other", STK, 5, 95.0)


async def test_trims_disabled_by_default():
    ib = OrderStub()
    held(ib)
    working_stop(ib)
    with pytest.raises(ExitAborted, match="trims disabled"):
        await IBBroker(Mandate(), ib=ib).place_exit(prop(**{**EXIT, "kind": "trim", "qty": 4}))
    assert ib.placed == [] and ib.cancelled == []


async def test_trim_flow_when_enabled(monkeypatch):
    import pm_agent.broker.ib as ibmod

    monkeypatch.setattr(ibmod, "TRIMS_ENABLED", True)
    ib = OrderStub()
    held(ib)
    working_stop(ib)
    await IBBroker(Mandate(), ib=ib, cancel_timeout_s=0.2).place_exit(
        prop(**{**EXIT, "kind": "trim", "qty": 4}))
    (_, stop_o), (_, exit_o) = ib.placed
    assert float(stop_o.totalQuantity) == 10 and float(exit_o.totalQuantity) == 4


async def test_replacement_stop_failure_reports_unprotected():
    class FailingStop(OrderStub):
        def placeOrder(self, contract, order):
            if order.orderType == "STP":
                raise RuntimeError("gateway rejected")
            return super().placeOrder(contract, order)

    ib = FailingStop()
    held(ib)
    working_stop(ib)
    with pytest.raises(ExitAborted, match="UNPROTECTED"):
        await IBBroker(Mandate(), ib=ib, cancel_timeout_s=0.2).place_exit(prop(**EXIT))
    assert ib.placed == []  # exit never sent


async def test_multiple_stops_share_one_cancel_deadline():
    import time

    ib = OrderStub(cancel="never")
    held(ib)
    working_stop(ib, oid=7, qty=5)
    working_stop(ib, oid=8, qty=5)
    t0 = time.monotonic()
    with pytest.raises(ExitAborted, match=r"\[7, 8\]"):
        await IBBroker(Mandate(), ib=ib, cancel_timeout_s=0.3).place_exit(prop(**EXIT))
    assert time.monotonic() - t0 < 0.55 and ib.cancelled == [7, 8] and ib.placed == []


# --- Task 12: executions backfill ------------------------------------------------------

async def test_executions_maps_like_live_fills_and_drops_combo_legs():
    from datetime import timedelta

    ib = StubIB()
    broker = IBBroker(Mandate(), ib=ib)
    bag = to_contract(SPREAD, leg_con_ids=[11, 22])

    def fill(contract, price, eid, order_id, ref, t, perm):
        ex = Execution(execId=eid, time=t, shares=Decimal(1), price=Decimal(price),
                       orderId=order_id, permId=perm, cumQty=Decimal(1), orderRef=ref)
        return Fill(contract=contract, execution=ex, commissionReport=CommissionReport(),
                    time=t)

    t0, t1 = NOW, NOW + timedelta(minutes=5)
    leg1 = Option("AAPL", "20270115", 100, "C", "SMART", multiplier="100", currency="USD")
    leg2 = Option("AAPL", "20270115", 110, "C", "SMART", multiplier="100", currency="USD")
    stock = Stock("AAPL", "SMART", "USD")
    fills = [fill(stock, "100", "s", 5, "pm-abc", t1, 70),
             fill(leg1, "5.0", "a", 9, "pm-s", t0, 80),
             fill(leg2, "1.8", "b", 9, "pm-s", t0, 80),
             fill(bag, "3.2", "c", 9, "pm-s", t0, 80),
             fill(leg1, "4.0", "m", 0, "", t0, 90)]  # the owner's own option trade
    seen = {}

    async def req(execFilter=None):
        seen["filter"] = execFilter
        return fills

    ib.reqExecutionsAsync = req
    evs = await broker.executions(datetime(2026, 12, 8, 14, 0, tzinfo=UTC))
    assert [(e.order_ref, e.kind, e.price, e.ib_order_id) for e in evs] == [
        ("pm-s", "entry", 3.2, 9), ("", "entry", 4.0, 0), ("pm-abc", "entry", 100.0, 5)]
    assert seen["filter"].time == "20261208-14:00:00"
    await broker.executions(None)
    assert seen["filter"].time == ""


# --- Task 12 fix round 4: one definition of stop room; a distinct gap-stop ref ----------

def test_stop2_ref_parses_as_a_stop():
    from pm_agent.broker.base import stop_order_ref

    assert stop_order_ref("pm-x") == "pm-x:stop"
    assert stop_order_ref("pm-x", "stop2") == "pm-x:stop2"
    assert parse_order_ref("pm-x:stop2") == ("pm-x", "stop")


def test_stop_room_is_agent_qty_minus_remaining_agent_cover():
    from pm_agent.broker.base import OpenOrder, stop_room

    def stop(ref, side, qty, filled=0.0, inst=STK):
        return OpenOrder(order_ref=ref, ib_order_id=1, instrument=inst, side=side, qty=qty,
                         filled=filled, kind="stop", price=95.0)

    other = Instrument(kind="STK", symbol="MSFT")
    orders = [stop("pm-a", "SELL", 10, filled=4), stop("", "SELL", 50),  # manual: ignored
              stop("pm-a", "BUY", 3), stop("pm-b", "SELL", 9, inst=other)]
    assert stop_room(8, orders, STK, "SELL") == 2


async def test_place_stop_room_uses_callers_agent_qty():
    ib = OrderStub()
    held(ib, qty=15)  # 10 agent + 5 the owner's
    working_stop(ib, qty=6)
    broker = IBBroker(Mandate(), ib=ib)
    with pytest.raises(ValueError):  # 6 + 5 > the agent's 10
        await broker.place_stop("pm-abc", STK, 5, 95.0, agent_qty=10, role="stop2")
    oid = await broker.place_stop("pm-abc", STK, 4, 95.0, agent_qty=10, role="stop2")
    (_, o) = ib.placed[-1]
    assert o.orderId == oid and o.orderRef == "pm-abc:stop2"
    with pytest.raises(RuntimeError):  # the same role twice
        await broker.place_stop("pm-abc", STK, 1, 95.0, agent_qty=11, role="stop2")


# --- final review fixes ------------------------------------------------------------------

@pytest.mark.parametrize("over", [{"qty": 2}, {"side": "BUY"}])
async def test_place_exit_without_stop_never_oversells_or_flips(over):
    ib = OrderStub()
    held_option(ib, qty=1)
    with pytest.raises(ExitAborted, match="does not reduce"):
        await IBBroker(Mandate(), ib=ib).place_exit(
            prop(**{**EXIT, "instrument": OPT, "qty": 1, **over}))
    assert ib.placed == []


async def test_place_exit_without_stop_refuses_when_nothing_held():
    ib = OrderStub()
    with pytest.raises(ExitAborted):
        await IBBroker(Mandate(), ib=ib).place_exit(prop(**{**EXIT, "instrument": OPT,
                                                            "qty": 1}))
    assert ib.placed == []


async def test_place_exit_without_stop_counts_spread_from_its_legs():
    ib = OrderStub()
    held_option(ib, strike=100, qty=2)
    held_option(ib, strike=110, qty=-2)
    broker = IBBroker(Mandate(), ib=ib)
    with pytest.raises(ExitAborted):
        await broker.place_exit(prop(**{**EXIT, "id": "s1", "instrument": SPREAD, "qty": 3}))
    (exit_id,) = await broker.place_exit(prop(**{**EXIT, "id": "s2", "instrument": SPREAD,
                                                  "qty": 2}))
    assert [o.orderId for _, o in ib.placed] == [exit_id]


def test_trade_to_update_carries_ib_rejection_reason():
    from ib_async import TradeLogEntry

    from pm_agent.broker.base import is_rejection
    from pm_agent.broker.ib import trade_to_update

    order = Order(orderId=5, orderRef="pm-abc", action="BUY", totalQuantity=10)
    t = Trade(contract=Stock("AAPL", "SMART", "USD"), order=order,
              orderStatus=OrderStatus(orderId=5, status="Cancelled"))
    t.log.append(TradeLogEntry(NOW, "Cancelled", "Error 201, reqId 5: Order rejected",
                               201))
    u = trade_to_update(t)
    assert (u.kind, u.error_code) == ("entry", 201) and "rejected" in u.reason
    assert is_rejection(u)
    plain = Trade(contract=t.contract, order=order,
                  orderStatus=OrderStatus(orderId=5, status="Cancelled"))
    up = trade_to_update(plain)
    assert (up.error_code, up.reason) == (0, "") and not is_rejection(up)
    assert is_rejection(trade_to_update(Trade(
        contract=t.contract, order=order, orderStatus=OrderStatus(orderId=5,
                                                                  status="Inactive"))))


# ---------- option chain and implied volatility (thesis context) ----------

class ChainStub(OrderStub):
    def __init__(self, chains=(), iv=None):
        super().__init__()
        self.chains = list(chains)
        self.iv = iv
        self.mkt_cancelled = []

    async def reqSecDefOptParamsAsync(self, sym, fut_exch, sec_type, con_id):
        self.chain_req = (sym, fut_exch, sec_type, con_id)
        return self.chains

    def reqMktData(self, c, ticks="", snapshot=False):
        self.mkt_ticks = ticks
        return SimpleNamespace(impliedVolatility=self.iv)

    def cancelMktData(self, c):
        self.mkt_cancelled.append(c)


def _chain(exchange, exps, strikes):
    return SimpleNamespace(exchange=exchange, expirations=list(exps), strikes=list(strikes))


async def test_option_chain_reads_smart_expiries_and_strikes():
    ib = ChainStub(chains=[_chain("CBOE", ["20270115"], [1.0]),
                           _chain("SMART", ["20270115", "20261218"], [95.0, 100.0, 105.0])])
    broker = IBBroker(Mandate(mode="paper"), ib=ib)
    exps, strikes = await broker.option_chain("AAPL")
    assert exps == [date(2026, 12, 18), date(2027, 1, 15)]
    assert strikes == [95.0, 100.0, 105.0]
    assert ib.chain_req[0] == "AAPL" and ib.chain_req[2] == "STK"


async def test_option_chain_empty_when_ib_has_none():
    broker = IBBroker(Mandate(mode="paper"), ib=ChainStub(chains=[]))
    assert await broker.option_chain("AAPL") == ([], [])


async def test_implied_vol_is_percent_from_tick_106():
    ib = ChainStub(iv=0.312)
    broker = IBBroker(Mandate(mode="paper"), ib=ib)
    assert await broker.implied_vol("AAPL") == pytest.approx(31.2)
    assert ib.mkt_ticks == "106" and len(ib.mkt_cancelled) == 1


async def test_implied_vol_none_when_ib_sends_nothing(monkeypatch):
    import pm_agent.broker.ib as ibmod
    monkeypatch.setattr(ibmod, "_IV_WAIT_S", 0.05)
    ib = ChainStub(iv=float("nan"))
    broker = IBBroker(Mandate(mode="paper"), ib=ib)
    assert await broker.implied_vol("AAPL") is None
    assert len(ib.mkt_cancelled) == 1



# ---------- spread quotes built from leg quotes (delayed data has no combo quotes) ----------

def _q(bid, ask, ts=NOW):
    return Quote(bid=bid, ask=ask, last=None, ts=ts)


def test_spread_quote_from_legs_is_natural_debit_market():
    long_, short = _q(8.0, 8.4), _q(2.9, 3.1)
    q = spread_quote_from_legs([(1, long_), (-1, short)])
    assert q.bid == pytest.approx(8.0 - 3.1) and q.ask == pytest.approx(8.4 - 2.9)
    assert q.mid == pytest.approx((4.9 + 5.5) / 2)


def test_spread_quote_from_legs_uses_oldest_leg_time():
    early = datetime(2026, 12, 8, 14, 0, tzinfo=UTC)
    q = spread_quote_from_legs([(1, _q(8.0, 8.4, NOW)), (-1, _q(2.9, 3.1, early))])
    assert q.ts == early


def test_spread_quote_from_legs_missing_leg_side_has_no_mid():
    q = spread_quote_from_legs([(1, _q(8.0, 8.4)), (-1, _q(None, 3.1))])
    assert q.mid is None


class SpreadQuoteStub(OrderStub):
    """Combo tickers come back empty (as on delayed data); legs have quotes."""

    def __init__(self, leg_quotes):
        super().__init__()
        self.leg_quotes = leg_quotes  # strike -> (bid, ask)
        self.ticker_reqs = []

    async def qualifyContractsAsync(self, c):
        c.conId = c.conId or int(getattr(c, "strike", 0) or 0) or 1
        return [c]

    async def reqTickersAsync(self, c):
        self.ticker_reqs.append(c.secType)
        if c.secType == "BAG":
            return [Ticker(contract=c)]
        bid, ask = self.leg_quotes[c.strike]
        return [Ticker(contract=c, bid=bid, ask=ask, time=NOW)]


ACN_SPREAD = Instrument(kind="SPREAD", symbol="ACN", multiplier=100, legs=(
    OptionLeg(right="C", strike=255.0, expiry=date(2027, 1, 15), ratio=1),
    OptionLeg(right="C", strike=275.0, expiry=date(2027, 1, 15), ratio=-1)))


async def test_delayed_spread_quote_is_built_from_legs():
    ib = SpreadQuoteStub({255.0: (8.0, 8.4), 275.0: (2.9, 3.1)})
    broker = IBBroker(Mandate(mode="paper", market_data="delayed"), ib=ib)
    q = await broker.quote(ACN_SPREAD)
    assert q.bid == pytest.approx(4.9) and q.ask == pytest.approx(5.5)
    assert "BAG" not in ib.ticker_reqs  # no point asking: delayed data has no combo quote


async def test_live_spread_quote_falls_back_to_legs_when_combo_is_empty():
    ib = SpreadQuoteStub({255.0: (8.0, 8.4), 275.0: (2.9, 3.1)})
    broker = IBBroker(Mandate(mode="paper"), ib=ib)
    q = await broker.quote(ACN_SPREAD)
    assert q.mid == pytest.approx(5.2)
    assert ib.ticker_reqs[0] == "BAG"


class SlowLegsStub(SpreadQuoteStub):
    """Leg tickers come back empty the first ``empty_first`` times each leg is asked
    (as delayed option data does at the open), then with the scripted quote."""

    def __init__(self, leg_quotes, empty_first):
        super().__init__(leg_quotes)
        self.empty_first = empty_first
        self.asks: dict[float, int] = {}

    async def reqTickersAsync(self, c):
        if c.secType != "BAG":
            n = self.asks.get(c.strike, 0)
            self.asks[c.strike] = n + 1
            if n < self.empty_first:
                self.ticker_reqs.append(c.secType)
                return [Ticker(contract=c)]
        return await super().reqTickersAsync(c)


async def test_spread_leg_quotes_are_retried_until_both_sides_arrive(monkeypatch):
    import pm_agent.broker.ib as ibmod

    monkeypatch.setattr(ibmod, "_LEG_RETRY_S", 0.0)
    ib = SlowLegsStub({255.0: (8.0, 8.4), 275.0: (2.9, 3.1)}, empty_first=2)
    broker = IBBroker(Mandate(mode="paper", market_data="delayed"), ib=ib)
    q = await broker.quote(ACN_SPREAD)
    assert q.bid == pytest.approx(4.9) and q.ask == pytest.approx(5.5)


async def test_spread_leg_quote_retries_are_bounded(monkeypatch):
    import pm_agent.broker.ib as ibmod

    monkeypatch.setattr(ibmod, "_LEG_RETRY_S", 0.0)
    ib = SlowLegsStub({255.0: (8.0, 8.4), 275.0: (2.9, 3.1)}, empty_first=99)
    broker = IBBroker(Mandate(mode="paper", market_data="delayed"), ib=ib)
    q = await broker.quote(ACN_SPREAD)
    assert q.mid is None
    assert ib.asks[255.0] == ibmod._LEG_QUOTE_TRIES


class StrikesStub(OrderStub):
    def __init__(self, strikes):
        super().__init__()
        self.strikes = strikes
        self.details_req = None

    async def reqContractDetailsAsync(self, c):
        self.details_req = c
        return [SimpleNamespace(contract=SimpleNamespace(strike=k)) for k in self.strikes]


async def test_option_strikes_lists_one_expiry_from_contract_details():
    ib = StrikesStub([105.0, 95.0, 100.0, 100.0])
    broker = IBBroker(Mandate(mode="paper"), ib=ib)
    assert await broker.option_strikes("AAPL", date(2027, 1, 15)) == [95.0, 100.0, 105.0]
    c = ib.details_req
    assert (c.secType, c.symbol, c.lastTradeDateOrContractMonth, c.right, c.exchange) == \
        ("OPT", "AAPL", "20270115", "C", "SMART")


async def test_spread_liquidity_is_the_widest_leg_not_the_combo(monkeypatch):
    """Legs 8.0/8.4 (4.9%) and 2.9/3.1 (6.7%): each liquid. Their combo 4.9/5.5 is
    11.5% wide only because the two legs' widths add; the limit must see 6.7%."""
    ib = SpreadQuoteStub({255.0: (8.0, 8.4), 275.0: (2.9, 3.1)})
    broker = IBBroker(Mandate(mode="paper", market_data="delayed"), ib=ib)

    async def oi(inst):
        return 500

    monkeypatch.setattr(broker, "_open_interest", oi)
    liq = await broker.liquidity(ACN_SPREAD)
    assert liq.spread_pct == pytest.approx(0.2 / 3.0 * 100)
    assert liq.open_interest == 500


# --- FX dark (weekend): fall back to the last good rate ---------------------------------

class FxStubIB:
    """accountValues + Forex tickers only; ``mid`` None = FX closed (no quote)."""

    def __init__(self, values, mid=None):
        self.values, self.mid = values, mid
        self.disconnectedEvent = _Ev()
        self.errorEvent = _Ev()
        self.execDetailsEvent = _Ev()
        self.orderStatusEvent = _Ev()

    def accountValues(self, account):
        return self.values

    async def reqTickersAsync(self, *contracts):
        return [SimpleNamespace(midpoint=lambda: self.mid if self.mid is not None
                                else float("nan"))]


EUR_NAV = [av("NetLiquidation", "4600", "EUR"), av("ExchangeRate", "1.00", "EUR")]


async def test_usd_rates_falls_back_to_last_good_rate_with_warning(caplog):
    ib = FxStubIB(EUR_NAV, mid=1.087)
    b = IBBroker(Mandate(mode="dry_run"), ib=ib)
    assert (await b._usd_rates())["EUR"] == pytest.approx(1.087)
    ib.mid = None  # weekend: no quote, no ExchangeRate for USD
    with caplog.at_level("WARNING"):
        rates = await b._usd_rates()
    assert rates["EUR"] == pytest.approx(1.087)
    assert await b.nav_usd() == pytest.approx(4600 * 1.087)
    assert any("stale" in r.message.lower() for r in caplog.records)


async def test_usd_rates_raises_when_never_had_a_rate():
    b = IBBroker(Mandate(mode="dry_run"), ib=FxStubIB(EUR_NAV))
    with pytest.raises(ValueError, match="EUR->USD"):
        await b._usd_rates()


async def test_usd_rates_stale_rate_expires():
    ib = FxStubIB(EUR_NAV, mid=1.087)
    b = IBBroker(Mandate(mode="dry_run"), ib=ib)
    await b._usd_rates()
    b._fx_ts = datetime.now(UTC) - timedelta(days=6)
    ib.mid = None
    with pytest.raises(ValueError, match="EUR->USD"):
        await b._usd_rates()


async def test_usd_rates_uses_persisted_rate_after_restart():
    saved = []
    ib = FxStubIB(EUR_NAV, mid=1.087)
    b1 = IBBroker(Mandate(mode="dry_run"), ib=ib, fx_save=lambda r, t: saved.append((r, t)))
    await b1._usd_rates()
    assert saved and saved[-1][0] == pytest.approx(1.087)
    ib2 = FxStubIB(EUR_NAV)  # fresh process, FX dark
    b2 = IBBroker(Mandate(mode="dry_run"), ib=ib2, fx_load=lambda: saved[-1])
    assert (await b2._usd_rates())["EUR"] == pytest.approx(1.087)


class SlowStockStub(OrderStub):
    """The stock's ticker is empty the first ``empty_first`` times it is asked, as
    delayed data is right after the open, then has a market."""

    def __init__(self, empty_first):
        super().__init__()
        self.empty_first = empty_first
        self.asks = 0

    async def qualifyContractsAsync(self, c):
        c.conId = c.conId or 1
        return [c]

    async def reqTickersAsync(self, c):
        self.asks += 1
        if self.asks <= self.empty_first:
            return [Ticker(contract=c)]
        return [Ticker(contract=c, bid=100.0, ask=100.2, time=NOW)]


_STK = Instrument(kind="STK", symbol="PLTR")


async def test_stock_quote_is_retried_until_the_delayed_market_arrives(monkeypatch):
    import pm_agent.broker.ib as ibmod

    monkeypatch.setattr(ibmod, "_LEG_RETRY_S", 0.0)
    ib = SlowStockStub(empty_first=2)
    broker = IBBroker(Mandate(mode="paper", market_data="delayed"), ib=ib)
    q = await broker.quote(_STK)
    assert q.mid == pytest.approx(100.1) and ib.asks == 3


async def test_stock_quote_retries_are_bounded(monkeypatch):
    import pm_agent.broker.ib as ibmod

    monkeypatch.setattr(ibmod, "_LEG_RETRY_S", 0.0)
    ib = SlowStockStub(empty_first=99)
    broker = IBBroker(Mandate(mode="paper", market_data="delayed"), ib=ib)
    q = await broker.quote(_STK)
    assert q.mid is None and ib.asks == ibmod._LEG_QUOTE_TRIES


# --- dead link behind a live socket -----------------------------------------------------------

async def test_link_ok_is_false_when_ib_does_not_answer(monkeypatch):
    import asyncio

    import pm_agent.broker.ib as mod

    monkeypatch.setattr(mod, "_REQ_TIMEOUT_S", 0.01)
    stub = OrderStub()
    b = IBBroker(Mandate(), ib=stub)
    b.is_connected = lambda: True
    assert await b.link_ok()

    async def silent():
        await asyncio.sleep(5)

    stub.reqAllOpenOrdersAsync = silent
    assert not await b.link_ok()
    b.is_connected = lambda: False
    assert not await b.link_ok()


def test_link_loss_codes_are_tracked():
    b = IBBroker(Mandate(), ib=OrderStub())
    assert not b.link_lost()
    b._on_error(-1, 1100, "lost", None)
    assert b.link_lost()
    b._on_error(-1, 2104, "farm ok", None)
    assert b.link_lost()
    b._on_error(-1, 1102, "restored", None)
    assert not b.link_lost()
