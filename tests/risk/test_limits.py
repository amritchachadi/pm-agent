import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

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


def run(p=None, portfolio=None, q=None, limits=LIMITS, mandate=MANDATE, liq=GOOD_LIQ,
        us_etfs=frozenset(), **kw):
    p = p or prop()
    if portfolio is None:  # options need a bigger NAV to fit the 1% risk cap
        portfolio = pf() if p.instrument.kind == "STK" else pf(nav=50000, sod=50000, hwm=50000)
    return check_limits(p, portfolio, q or quote(), NOW, limits, mandate, liq,
                        us_etfs=us_etfs, **kw)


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
    res = run(p=p, portfolio=pf(positions=[pos()]), liq=Liquidity(None, None, None))
    assert res.ok, res.reasons


def test_exit_still_needs_quote():
    p = prop(kind="exit", side="SELL")
    res = run(p=p, portfolio=pf(positions=[pos()]), q=quote(bid=None, ask=None))
    assert not res.ok and has(res, "no valid quote")


def test_adjust_stop_needs_no_quote():
    p = prop(kind="adjust_stop", side="SELL")
    res = run(p=p, portfolio=pf(positions=[pos()]), q=quote(bid=None, ask=None))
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
    res = run(p=p, limits=lim, portfolio=pf())  # NAV 5000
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


def _spread(long_strike, short_strike, right="C"):
    return Instrument(
        kind="SPREAD", symbol="AAPL", multiplier=100,
        legs=(OptionLeg(right=right, strike=long_strike, expiry=EXP, ratio=1),
              OptionLeg(right=right, strike=short_strike, expiry=EXP, ratio=-1)),
    )


def _spread_prop(inst, side="BUY"):
    return prop(inst=inst, side=side, qty=1, limit=2.0, max_loss=200.0, exposure=200.0)


def test_credit_spread_blocks_unless_allowed():
    bear_call = _spread(110, 100, "C")  # long higher call, short lower call = credit
    res = run(p=_spread_prop(bear_call), q=quote(1.9, 2.1))
    assert not res.ok and has(res, "credit spread")
    res = run(p=_spread_prop(bear_call), q=quote(1.9, 2.1), limits=Limits(allow_credit_spreads=True))
    assert not has(res, "credit spread")


def test_put_spread_classification_from_legs():
    assert run(p=_spread_prop(_spread(100, 90, "P")), q=quote(1.9, 2.1)).ok  # bear put debit
    res = run(p=_spread_prop(_spread(90, 100, "P")), q=quote(1.9, 2.1))  # bull put credit
    assert has(res, "credit spread")


def test_selling_a_spread_is_credit():
    res = run(p=_spread_prop(_spread(100, 110), side="SELL"), q=quote(1.9, 2.1))
    assert has(res, "credit spread")


def test_unclassifiable_spread_blocks():
    one_leg = Instrument(kind="SPREAD", symbol="AAPL", multiplier=100, legs=(CALL,))
    assert has(run(p=_spread_prop(one_leg), q=quote(1.9, 2.1)), "credit spread")


def test_multi_leg_opt_rejected():
    inst = Instrument(kind="OPT", symbol="AAPL", multiplier=100, legs=(CALL, SHORT_CALL))
    res = run(p=_spread_prop(inst), q=quote(1.9, 2.1))
    assert not res.ok and has(res, "exactly one leg")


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
    held = pos(Instrument(kind="STK", symbol="SPY"))
    assert run(p=p, portfolio=pf(positions=[held]), us_etfs=frozenset({"SPY"})).ok


def test_option_cost_matches_passes():
    p = prop(inst=OPT, qty=2, limit=2.0, max_loss=400.0, exposure=400.0)
    res = run(p=p, q=quote(1.9, 2.1), portfolio=pf(nav=50000, sod=50000, hwm=50000))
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


# ---- review fixes ----
HELD_STK = pos()  # 10 AAPL
HELD_OPT = pos(OPT, mv=300, risk=300, qty=2)


def test_exit_buy_unheld_blocks():
    res = run(p=prop(kind="exit", side="BUY", qty=1000))
    assert not res.ok and has(res, "no open position")


def test_trim_oversell_stock_blocks():
    res = run(p=prop(kind="trim", side="SELL", qty=100), portfolio=pf(positions=[HELD_STK]))
    assert not res.ok and has(res, "exceeds the 10 held")


def test_exit_wrong_side_blocks():
    res = run(p=prop(kind="exit", side="BUY", qty=5), portfolio=pf(positions=[HELD_STK]))
    assert not res.ok and has(res, "closing side")


def test_oversell_option_blocks():
    p = prop(inst=OPT, kind="exit", side="SELL", qty=5, limit=2.0)
    res = run(p=p, portfolio=pf(positions=[HELD_OPT]), q=quote(1.9, 2.1))
    assert not res.ok and has(res, "exceeds the 2 held")


def test_exit_of_different_legs_not_matched():
    other = Instrument(kind="OPT", symbol="AAPL", multiplier=100,
                       legs=(OptionLeg(right="C", strike=105, expiry=EXP, ratio=1),))
    p = prop(inst=other, kind="exit", side="SELL", qty=1, limit=2.0)
    assert not run(p=p, portfolio=pf(positions=[HELD_OPT]), q=quote(1.9, 2.1)).ok


def test_full_exit_passes():
    p = prop(kind="exit", side="SELL", qty=10)
    assert run(p=p, portfolio=pf(positions=[HELD_STK])).ok
    p = prop(inst=OPT, kind="expiry_close", side="SELL", qty=2, limit=2.0)
    assert run(p=p, portfolio=pf(positions=[HELD_OPT]), q=quote(1.9, 2.1)).ok


def test_adjust_stop_requires_position():
    res = run(p=prop(kind="adjust_stop", side="SELL"))
    assert not res.ok and has(res, "no open position")


def test_understated_stock_exposure_still_trips_cap():
    res = run(p=prop(qty=50, exposure=1.0, max_loss=1.0), q=quote())  # 50 * 100 = 5000
    assert not res.ok and has(res, "single position")


def test_understated_option_exposure_still_trips_cap():
    p = prop(inst=OPT, qty=20, limit=2.0, max_loss=1.0, exposure=1.0)  # real cost 4000
    res = run(p=p, q=quote(1.9, 2.1), portfolio=pf(nav=10000, sod=10000, hwm=10000))
    assert not res.ok and has(res, "single position") and has(res, "risk per trade")


def test_risk_per_trade_blocks_stock_with_wide_stop():
    p = prop(qty=5, max_loss=1.0, exposure=500.0)
    p = p.model_copy(update={"stop_price": 80.0})  # real loss 100 > 50
    res = run(p=p)
    assert not res.ok and has(res, "risk per trade")


def test_stock_entry_requires_stop():
    p = prop().model_copy(update={"stop_price": None})
    res = run(p=p)
    assert not res.ok and has(res, "stop")


def test_nonpositive_limit_price_blocks():
    res = run(p=prop(limit=0.0))
    assert not res.ok and has(res, "limit price")


def test_fop_gated_as_futures():
    fop = Instrument(kind="FOP", symbol="ES", multiplier=50, exchange="CME",
                     legs=(OptionLeg(right="C", strike=5000, expiry=EXP, ratio=1),))
    p = prop(inst=fop, qty=1, limit=2.0, max_loss=100.0, exposure=100.0)
    p = p.model_copy(update={"stop_price": None})
    res = run(p=p, q=quote(1.9, 2.1))
    assert not res.ok and has(res, "futures are disabled")
    lim = Limits(futures_enabled=True)
    res = run(p=p, q=quote(1.9, 2.1), limits=lim, portfolio=pf(nav=20000, sod=20000, hwm=20000))
    assert res.ok, res.reasons
    held = pos(MES, mv=0, risk=10, qty=-1)  # short future counts by abs(qty)
    res = run(p=p, q=quote(1.9, 2.1), limits=lim,
              portfolio=pf(nav=20000, sod=20000, hwm=20000, positions=[held]))
    assert has(res, "contracts")


def test_future_dated_quote_blocks():
    res = run(q=quote(age=-30))
    assert not res.ok and has(res, "future")
    assert run(q=quote(age=-2)).ok


def test_us_etfs_is_required():
    import pytest

    with pytest.raises(TypeError):
        check_limits(prop(), pf(), quote(), NOW, LIMITS, MANDATE, GOOD_LIQ)  # type: ignore[call-arg]


# --- pending (synthetic unfilled-entry) positions never count as holdings to close ---


def pending_pos(qty=10):
    return Position(instrument=STK, qty=qty, avg_cost=100, market_value_usd=qty * 100.0,
                    risk_usd=qty * 5.0, pending=True)


def test_exit_blocked_when_only_pending_position():
    p = prop(kind="exit", side="SELL", qty=1)
    res = run(p=p, portfolio=pf(positions=[pending_pos(10)]))
    assert not res.ok and has(res, "no open position")


def test_exit_sized_against_real_holding_only():
    book = pf(positions=[pending_pos(10), pos(qty=4, mv=400.0)])
    res = run(p=prop(kind="exit", side="SELL", qty=5), portfolio=book)
    assert not res.ok and has(res, "exceeds the 4 held")
    res = run(p=prop(kind="exit", side="SELL", qty=4), portfolio=book)
    assert res.ok, res.reasons


def test_pending_position_still_counts_for_entry_budgets():
    # 4 real + 1 pending distinct instruments: a 6th is over max_open_positions (5)
    others = [pos(inst=Instrument(kind="STK", symbol=s), mv=100.0) for s in "ABCD"]
    book = pf(positions=[*others, pending_pos(1)])
    res = run(p=prop(inst=Instrument(kind="STK", symbol="MSFT")), portfolio=book)
    assert not res.ok and has(res, "open positions")


# --- final review fixes -------------------------------------------------------------------

NEAR = date(2026, 12, 11)  # 3 NYSE sessions after 2026-12-08: inside the 5-session window
EDGE = date(2026, 12, 15)  # exactly 5 sessions: still too close
CLEAR = date(2026, 12, 16)  # 6 sessions: allowed


def opt_on(expiry, kind="OPT"):
    if kind == "SPREAD":
        return Instrument(kind="SPREAD", symbol="AAPL", multiplier=100,
                          legs=(OptionLeg(right="C", strike=100, expiry=expiry, ratio=1),
                                OptionLeg(right="C", strike=110, expiry=expiry, ratio=-1)))
    exchange = "SMART" if kind == "OPT" else "CME"
    return Instrument(kind=kind, symbol="AAPL", multiplier=100, exchange=exchange,
                      legs=(OptionLeg(right="C", strike=100, expiry=expiry, ratio=1),))


@pytest.mark.parametrize("kind", ["OPT", "FOP", "SPREAD"])
@pytest.mark.parametrize("expiry", [NEAR, EDGE, date(2026, 12, 8)])
def test_option_entry_too_close_to_expiry_blocks(kind, expiry):
    """I4: within expiry_propose_days sessions the position would be expiry-closed at
    once; the LLM picks contracts, so the code enforces the floor (fail closed)."""
    res = run(p=prop(inst=opt_on(expiry, kind), max_loss=1000.0, exposure=1000.0))
    assert not res.ok and has(res, "too close to expiry")


def test_option_entry_past_the_expiry_window_is_not_blocked_for_it():
    res = run(p=prop(inst=opt_on(CLEAR), max_loss=1000.0, exposure=1000.0))
    assert not has(res, "too close to expiry")


def test_option_entry_without_any_expiry_blocks():
    no_exp = Instrument(kind="FOP", symbol="MES", multiplier=5, exchange="CME")
    res = run(p=prop(inst=no_exp, max_loss=1000.0, exposure=1000.0))
    assert not res.ok and has(res, "expiry")


def test_expiry_close_of_near_option_is_never_blocked_for_expiry():
    inst = opt_on(NEAR)
    held = pf([pos(inst=inst, qty=2, mv=400.0, risk=400.0)], nav=50000, sod=50000, hwm=50000)
    p = prop(inst=inst, kind="expiry_close", side="SELL", qty=2, limit=2.0)
    res = run(p=p, portfolio=held)
    assert res.ok, res.reasons


@pytest.mark.parametrize("stop", [100.0, 100.5, 0.0, -1.0])
def test_buy_stock_entry_needs_stop_below_limit(stop):
    """I5: a stop at/above the limit (e.g. after a requote moved the limit below the
    memo's stop) would trigger at once; abs(limit - stop) hid it."""
    p = prop().model_copy(update={"stop_price": stop})
    res = run(p=p)
    assert not res.ok and has(res, "stop")


def test_buy_future_entry_needs_stop_below_limit():
    p = prop(inst=MES, limit=5000.0, qty=1, max_loss=10.0, exposure=10.0)
    p = p.model_copy(update={"stop_price": 5001.0})
    res = run(p=p, limits=Limits(futures_enabled=True, futures_min_nav_usd=0))
    assert has(res, "stop 5001 must be below the limit")


def test_sell_entry_needs_stop_above_limit():
    p = prop(side="SELL").model_copy(update={"stop_price": 95.0})
    res = run(p=p, mandate=Mandate(long_only_stocks=False))
    assert not res.ok and has(res, "must be above the limit")
