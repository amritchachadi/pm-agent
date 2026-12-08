import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from pm_agent.config import Limits, Mandate
from pm_agent.models import Instrument, OptionLeg, Portfolio, Position, Proposal, Quote
from pm_agent.risk.limits import Liquidity, check_limits, load_us_etfs, trading_halted

NOW = datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)
LIMITS = Limits()
MANDATE = Mandate()
EXP = date(2027, 1, 15)
GOOD_LIQ = Liquidity(adv=5_000_000, spread_pct=2.0, open_interest=2000)

STK = Instrument(kind="STK", symbol="AAPL")
CALL = OptionLeg(right="C", strike=100, expiry=EXP, ratio=1)
SHORT_CALL = OptionLeg(right="C", strike=110, expiry=EXP, ratio=-1)
OPT = Instrument(kind="OPT", symbol="AAPL", multiplier=100, legs=(CALL,))
SHORT_OPT = Instrument(kind="OPT", symbol="AAPL", multiplier=100, legs=(SHORT_CALL,))
SPREAD = Instrument(kind="SPREAD", symbol="AAPL", multiplier=100, legs=(CALL, SHORT_CALL))
MES = Instrument(kind="FUT", symbol="MES", multiplier=5, exchange="CME")


def quote(bid=99.9, ask=100.1, age=5):
    return Quote(bid=bid, ask=ask, last=100.0, ts=NOW - timedelta(seconds=age))


def pos(inst=STK, mv=1000.0, risk=50.0, qty=10):
    return Position(instrument=inst, qty=qty, avg_cost=100, market_value_usd=mv, risk_usd=risk)


def pf(positions=(), nav=5000.0, sod=5000.0, hwm=5000.0):
    return Portfolio(nav_usd=nav, start_of_day_nav_usd=sod, high_water_usd=hwm,
                     positions=list(positions), as_of=NOW)


def prop(inst=STK, kind="entry", side="BUY", qty=5, limit=100.0, max_loss=25.0,
         exposure=500.0, regime="risk_on"):
    return Proposal(
        created_at=NOW, kind=kind, instrument=inst, side=side, qty=qty, limit_price=limit,
        stop_price=95.0, max_loss_usd=max_loss, exposure_usd=exposure, memo=None,
        verdict=None, regime=regime,
    )


def run(p=None, portfolio=None, q=None, limits=LIMITS, mandate=MANDATE, liq=GOOD_LIQ, **kw):
    return check_limits(p or prop(), portfolio or pf(), q or quote(), NOW, limits, mandate,
                        liq, **kw)


def has(res, text):
    return any(text in r for r in res.reasons)


def test_clean_stock_entry_ok():
    res = run()
    assert res.ok and res.reasons == []


def test_nan_quote_blocks():
    res = run(q=quote(bid=math.nan, ask=math.nan))
    assert not res.ok and has(res, "no valid quote")


def test_stale_quote_blocks():
    res = run(q=quote(age=61))
    assert not res.ok and has(res, "stale")


def test_stale_quote_ignored_in_dry_run():
    res = run(q=quote(age=600), mandate=Mandate(mode="dry_run"))
    assert res.ok


def test_naive_quote_timestamp_blocks_not_raises():
    q = Quote(bid=99.9, ask=100.1, last=100.0, ts=datetime(2026, 12, 8, 14, 59))
    res = run(q=q)
    assert not res.ok and has(res, "timestamp")


def test_daily_loss_halts():
    h = trading_halted(pf(nav=4840), LIMITS)
    assert h is not None and "daily" in h.lower()
    res = run(portfolio=pf(nav=4840))
    assert not res.ok and has(res, "daily")


def test_drawdown_halts():
    h = trading_halted(pf(nav=4490, sod=4490), LIMITS)
    assert h is not None and "drawdown" in h.lower()


def test_no_halt_when_healthy():
    assert trading_halted(pf(), LIMITS) is None


def test_invalid_nav_halts():
    assert trading_halted(pf(nav=math.nan), LIMITS) is not None
    assert trading_halted(pf(sod=0), LIMITS) is not None


def test_exit_allowed_when_halted():
    p = prop(kind="exit", side="SELL", exposure=500.0)
    res = run(p=p, portfolio=pf(nav=4000, sod=5000, hwm=5000, positions=[pos()] * 6))
    assert res.ok, res.reasons


def test_exit_skips_liquidity_and_exposure():
    p = prop(kind="trim", side="SELL", exposure=99999.0)
    res = run(p=p, liq=Liquidity(None, None, None))
    assert res.ok, res.reasons


def test_exit_still_needs_quote():
    p = prop(kind="exit", side="SELL")
    res = run(p=p, q=quote(bid=None, ask=None))
    assert not res.ok and has(res, "no valid quote")


def test_adjust_stop_needs_no_quote():
    p = prop(kind="adjust_stop", side="SELL")
    res = run(p=p, q=quote(bid=None, ask=None))
    assert res.ok, res.reasons


def test_max_open_positions_blocks():
    res = run(portfolio=pf(positions=[pos(Instrument(kind="STK", symbol=f"S{i}")) for i in range(5)]))
    assert not res.ok and has(res, "open positions")


def test_adding_to_existing_position_not_counted_as_new():
    others = [pos(Instrument(kind="STK", symbol=f"S{i}"), mv=100) for i in range(4)]
    res = run(portfolio=pf(positions=others + [pos(mv=100)]))
    assert res.ok, res.reasons


def test_single_position_cap_blocks():
    res = run(p=prop(exposure=1001.0))  # 20% of 5000 = 1000
    assert not res.ok and has(res, "single position")


def test_single_position_includes_existing_same_symbol():
    res = run(p=prop(exposure=500.0), portfolio=pf(positions=[pos(mv=600)]))
    assert not res.ok and has(res, "single position")


def test_gross_budget_blocks_by_regime():
    # risk_off budget 30% of 5000 = 1500; existing 1000 + 600
    other = pos(Instrument(kind="STK", symbol="MSFT"), mv=1000)
    res = run(p=prop(exposure=600.0, regime="risk_off"), portfolio=pf(positions=[other]))
    assert not res.ok and has(res, "gross exposure")


def test_gross_uses_risk_for_options():
    other = pos(OPT, mv=3000, risk=100)  # counts 100, not 3000
    res = run(p=prop(exposure=500.0, regime="risk_off"), portfolio=pf(positions=[other]))
    assert res.ok, res.reasons


def test_unknown_regime_blocks():
    p = prop()
    object.__setattr__(p, "regime", "weird")
    res = run(p=p)
    assert not res.ok and has(res, "regime")


def test_futures_disabled_blocks():
    p = prop(inst=MES, qty=1, exposure=100.0, max_loss=100.0)
    res = run(p=p)
    assert not res.ok and has(res, "futures are disabled")


def test_futures_nav_floor_blocks():
    lim = Limits(futures_enabled=True)
    p = prop(inst=MES, qty=1, exposure=100.0, max_loss=100.0)
    res = run(p=p, limits=lim)
    assert not res.ok and has(res, "15000")


def test_futures_contract_cap_blocks():
    lim = Limits(futures_enabled=True)
    held = pos(MES, mv=0, risk=100, qty=1)
    p = prop(inst=MES, qty=1, exposure=100.0, max_loss=100.0)
    res = run(p=p, portfolio=pf(nav=20000, sod=20000, hwm=20000, positions=[held]), limits=lim)
    assert not res.ok and has(res, "contracts")


def test_futures_ok_when_enabled_and_funded():
    lim = Limits(futures_enabled=True)
    p = prop(inst=MES, qty=1, exposure=100.0, max_loss=100.0)
    res = run(p=p, portfolio=pf(nav=20000, sod=20000, hwm=20000), limits=lim,
              liq=Liquidity(None, None, None))
    assert res.ok, res.reasons


def test_stock_short_entry_blocks():
    res = run(p=prop(side="SELL"))
    assert not res.ok and has(res, "long-only")


def test_short_call_uncovered_blocks():
    p = prop(inst=SHORT_OPT, side="BUY", qty=1, limit=2.0, max_loss=200.0, exposure=200.0)
    res = run(p=p, q=quote(1.9, 2.1))
    assert not res.ok and has(res, "uncovered short option")


def test_sell_of_long_call_entry_is_uncovered_short():
    p = prop(inst=OPT, side="SELL", qty=1, limit=2.0, max_loss=200.0, exposure=200.0)
    res = run(p=p, q=quote(1.9, 2.1))
    assert not res.ok and has(res, "uncovered short option")


def test_short_covered_only_by_same_right_and_expiry():
    other_exp = OptionLeg(right="C", strike=100, expiry=date(2027, 2, 19), ratio=1)
    inst = Instrument(kind="SPREAD", symbol="AAPL", multiplier=100, legs=(other_exp, SHORT_CALL))
    p = prop(inst=inst, qty=1, limit=2.0, max_loss=200.0, exposure=200.0)
    res = run(p=p, q=quote(1.9, 2.1))
    assert not res.ok and has(res, "uncovered short option")


def test_call_debit_spread_ok():
    p = prop(inst=SPREAD, qty=1, limit=2.0, max_loss=200.0, exposure=200.0)
    res = run(p=p, q=quote(1.9, 2.1))
    assert res.ok, res.reasons


def test_option_without_legs_blocks():
    inst = Instrument(kind="OPT", symbol="AAPL", multiplier=100)
    p = prop(inst=inst, qty=1, limit=2.0, max_loss=200.0, exposure=200.0)
    res = run(p=p, q=quote(1.9, 2.1))
    assert not res.ok and has(res, "legs")


def test_credit_spread_blocks_unless_allowed():
    p = prop(inst=SPREAD, qty=1, limit=-2.0, max_loss=200.0, exposure=200.0)
    q = Quote(bid=-2.1, ask=-1.9, last=None, ts=NOW)
    # mid is None for negative quotes, so test the credit flag via SELL side instead
    p2 = prop(inst=SPREAD, side="SELL", qty=1, limit=2.0, max_loss=200.0, exposure=200.0)
    res = run(p=p2, q=quote(1.9, 2.1))
    assert not res.ok and has(res, "credit spread")
    res = run(p=p2, q=quote(1.9, 2.1), limits=Limits(allow_credit_spreads=True))
    assert not has(res, "credit spread")
    res = run(p=p, q=q)
    assert has(res, "credit spread")


def test_stock_adv_blocks():
    res = run(liq=Liquidity(adv=500_000, spread_pct=None, open_interest=None))
    assert not res.ok and has(res, "volume")


def test_unknown_adv_blocks():
    res = run(liq=Liquidity(adv=None, spread_pct=None, open_interest=None))
    assert not res.ok and has(res, "volume")


def test_option_spread_blocks():
    p = prop(inst=OPT, qty=1, limit=2.0, max_loss=200.0, exposure=200.0)
    res = run(p=p, q=quote(1.9, 2.1), liq=Liquidity(None, 10.5, 2000))
    assert not res.ok and has(res, "bid/ask spread")


def test_option_open_interest_blocks():
    p = prop(inst=OPT, qty=1, limit=2.0, max_loss=200.0, exposure=200.0)
    res = run(p=p, q=quote(1.9, 2.1), liq=Liquidity(None, 2.0, 499))
    assert not res.ok and has(res, "open interest")


def test_option_unknown_liquidity_blocks():
    p = prop(inst=OPT, qty=1, limit=2.0, max_loss=200.0, exposure=200.0)
    res = run(p=p, q=quote(1.9, 2.1), liq=Liquidity(None, None, None))
    assert not res.ok and has(res, "bid/ask spread") and has(res, "open interest")


def test_us_etf_blocked_by_default():
    p = prop(inst=Instrument(kind="STK", symbol="SPY"))
    res = run(p=p, us_etfs=frozenset({"SPY"}))
    assert not res.ok and has(res, "ETF")


def test_us_etf_allowed_when_enabled():
    p = prop(inst=Instrument(kind="STK", symbol="SPY"))
    res = run(p=p, us_etfs=frozenset({"SPY"}), mandate=Mandate(allow_us_etfs=True))
    assert res.ok, res.reasons


def test_etf_exit_not_blocked():
    p = prop(inst=Instrument(kind="STK", symbol="SPY"), kind="exit", side="SELL")
    assert run(p=p, us_etfs=frozenset({"SPY"})).ok


def test_option_cost_matches_passes():
    p = prop(inst=OPT, qty=2, limit=2.0, max_loss=400.0, exposure=400.0)
    res = run(p=p, q=quote(1.9, 2.1), portfolio=pf(nav=10000, sod=10000, hwm=10000))
    assert res.ok, res.reasons


def test_option_cost_understated_blocks():
    p = prop(inst=OPT, qty=1, limit=2.0, max_loss=50.0, exposure=50.0)  # expected 200
    res = run(p=p, q=quote(1.9, 2.1))
    assert not res.ok and has(res, "option cost")


def test_option_cost_nan_blocks():
    p = prop(inst=OPT, qty=1, limit=2.0, max_loss=math.nan, exposure=200.0)
    res = run(p=p, q=quote(1.9, 2.1))
    assert not res.ok and has(res, "option cost")


def test_option_cost_within_tolerance_passes():
    p = prop(inst=OPT, qty=1, limit=2.0, max_loss=205.0, exposure=205.0)  # 2.5% off
    assert run(p=p, q=quote(1.9, 2.1)).ok


def test_reports_all_reasons():
    # stale quote + max positions + single position cap: exactly 3
    held = [pos(Instrument(kind="STK", symbol=f"S{i}"), mv=10) for i in range(5)]
    p = prop(exposure=1001.0)
    res = run(p=p, portfolio=pf(positions=held), q=quote(age=61))
    assert len(res.reasons) == 3, res.reasons


def test_load_us_etfs_reads_shipped_list():
    etfs = load_us_etfs(Path(__file__).resolve().parents[2] / "config")
    assert "SPY" in etfs and len(etfs) >= 35
    assert all(s == s.upper() for s in etfs)
