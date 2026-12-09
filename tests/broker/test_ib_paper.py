"""Integration tests against a running IB Gateway on a PAPER account.

Skipped unless PM_PAPER=1. Read-only: nothing here places orders.
Run: PM_PAPER=1 uv run pytest -m paper -v
Without market-data subscriptions: PM_PAPER=1 PM_MARKET_DATA=delayed uv run pytest -m paper -v
"""

import os

import pytest

from pm_agent.broker.ib import IBBroker
from pm_agent.config import Mandate
from pm_agent.models import Instrument

pytestmark = [
    pytest.mark.paper,
    pytest.mark.skipif(os.environ.get("PM_PAPER") != "1", reason="needs IB Gateway paper (PM_PAPER=1)"),
]


@pytest.fixture
async def broker():
    data = os.environ.get("PM_MARKET_DATA", "live")
    b = IBBroker(Mandate(mode="paper", live_trading=False, ib_client_id=91, market_data=data))
    yield b
    await b.disconnect()


async def test_connect_paper_account_id_starts_DU(broker):
    account = await broker.connect()
    assert account.startswith("DU")
    assert await broker.nav_usd() > 0


async def test_quote_AAPL_has_mid(broker):
    await broker.connect()
    q = await broker.quote(Instrument(kind="STK", symbol="AAPL"))
    assert q.mid is not None and q.mid > 0


async def test_bars_SPY_250_rows(broker):
    await broker.connect()
    df = await broker.bars("SPY", 250)
    assert len(df) == 250
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]


async def test_liquidity_SPY_adv_in_shares(broker):
    # SPY trades tens of millions of shares a day; a value near 1/100 of that would mean
    # IB reports volume in round lots and adv needs scaling.
    await broker.connect()
    liq = await broker.liquidity(Instrument(kind="STK", symbol="SPY"))
    assert liq.adv is not None and liq.adv > 10_000_000


async def test_option_chain_AAPL_lists_expiries_and_strikes(broker):
    await broker.connect()
    exps, strikes = await broker.option_chain("AAPL")
    assert len(exps) > 5 and len(strikes) > 20


async def test_implied_vol_AAPL_is_plausible_or_unknown(broker):
    # Delayed data may not carry implied volatility; None is allowed, nonsense is not.
    await broker.connect()
    iv = await broker.implied_vol("AAPL")
    print(f"AAPL implied vol: {iv}")
    assert iv is None or 5 < iv < 200


async def test_spread_quote_AAPL_call_spread_has_mid(broker):
    # On delayed data the quote is built from the legs; on live data from the combo.
    from datetime import date as _d

    from pm_agent.models import OptionLeg
    await broker.connect()
    exps, strikes = await broker.option_chain("AAPL")
    last = (await broker.bars("AAPL", 1))["close"].iloc[-1]
    # A monthly expiry (third Friday) with round strikes: listed on every chain.
    exp = next(e for e in exps if (e - _d.today()).days > 30 and e.weekday() == 4
               and 15 <= e.day <= 21)
    k1 = round(last / 10) * 10.0
    k2 = k1 + 10.0
    spread = Instrument(kind="SPREAD", symbol="AAPL", multiplier=100, legs=(
        OptionLeg(right="C", strike=k1, expiry=exp, ratio=1),
        OptionLeg(right="C", strike=k2, expiry=exp, ratio=-1)))
    q = await broker.quote(spread)
    print(f"AAPL {exp} {k1}/{k2} call spread: bid {q.bid} ask {q.ask}")
    assert q.mid is not None and 0 < q.mid < k2 - k1


async def test_option_strikes_for_a_monthly_AAPL_expiry(broker):
    from datetime import date as _d

    from pm_agent.data.technicals import monthly_expiries
    await broker.connect()
    exps, union = await broker.option_chain("AAPL")
    (exp,) = monthly_expiries(exps, today=_d.today(), limit=1)
    listed = await broker.option_strikes("AAPL", exp)
    print(f"AAPL {exp}: {len(listed)} strikes listed, {len(union)} in the chain union")
    assert len(listed) > 10 and set(listed) <= set(union)
