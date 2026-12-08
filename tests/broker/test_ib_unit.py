"""Unit tests for the ib_async adapter. Pure helpers plus IBBroker against a stub IB;
no network, no gateway."""

import math
from datetime import UTC, date, datetime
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
    ticker_to_quote,
    to_contract,
    usd_per_unit,
)
from pm_agent.config import Mandate
from pm_agent.models import Instrument, OptionLeg, Proposal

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
