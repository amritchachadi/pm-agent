import math

import pytest

from pm_agent.config import Limits
from pm_agent.models import Instrument, ThesisMemo
from pm_agent.risk.sizing import size_trade

NAV = 5000.0
LIMITS = Limits()


def memo(expression="stock", entry=100.0, stop=95.0, mlpu=None, symbol="AAPL"):
    return ThesisMemo(
        symbol=symbol, thesis="t", priced_in="p", catalyst="c", horizon_days=10,
        expression=expression, entry=entry, stop=stop, max_loss_per_unit=mlpu,
        target=entry * 1.1, confidence="medium",
    )


STK = Instrument(kind="STK", symbol="AAPL")
SPREAD = Instrument(kind="SPREAD", symbol="AAPL", multiplier=100)
MES = Instrument(kind="FUT", symbol="MES", multiplier=5, exchange="CME")


def test_stock_size_from_stop():
    r = size_trade(memo(), STK, NAV, LIMITS)
    assert (r.qty, r.max_loss_usd, r.exposure_usd, r.reason) == (10, 50.0, 1000.0, None)


def test_stock_capped_by_position_pct():
    r = size_trade(memo(entry=50, stop=49.5), STK, NAV, LIMITS)
    assert r.qty == 20
    assert r.exposure_usd == 1000.0
    assert r.max_loss_usd == pytest.approx(10.0)


def test_debit_spread_size():
    r = size_trade(memo("call_debit_spread", 1, None, 0.45), SPREAD, NAV, LIMITS)
    assert r.qty == 1
    assert r.max_loss_usd == pytest.approx(45.0)
    assert r.exposure_usd == pytest.approx(45.0)


def test_spread_too_expensive_zero():
    r = size_trade(memo("call_debit_spread", 1, None, 0.80), SPREAD, NAV, LIMITS)
    assert r.qty == 0
    assert r.reason == "risk per contract 80.00 > budget 50.00"


def test_micro_future_tight_stop():
    r = size_trade(memo("micro_future", 6000, 5990), MES, NAV, LIMITS)
    assert r.qty == 1
    assert r.max_loss_usd == 50.0


def test_micro_future_wide_stop_zero():
    r = size_trade(memo("micro_future", 6000, 5980), MES, NAV, LIMITS)
    assert r.qty == 0 and r.reason


def test_futures_capped_by_max_contracts():
    big = NAV * 10
    r = size_trade(memo("micro_future", 6000, 5990), MES, big, LIMITS)
    assert r.qty == 1  # raw 10, cap 1


@pytest.mark.parametrize("stop", [100.0, 105.0, None])
def test_stop_on_wrong_side_zero(stop):
    r = size_trade(memo(stop=stop), STK, NAV, LIMITS)
    assert r.qty == 0 and "stop" in r.reason


@pytest.mark.parametrize("mlpu", [None, 0, -1.0, float("nan")])
def test_option_bad_max_loss_zero(mlpu):
    r = size_trade(memo("long_call", 1, None, mlpu), SPREAD, NAV, LIMITS)
    assert r.qty == 0 and r.reason


@pytest.mark.parametrize("nav", [0.0, -5.0, float("nan"), float("inf")])
def test_bad_nav_zero(nav):
    r = size_trade(memo(), STK, nav, LIMITS)
    assert r.qty == 0 and r.reason and not math.isnan(r.max_loss_usd)


def test_nonfinite_entry_zero():
    r = size_trade(memo(entry=float("nan")), STK, NAV, LIMITS)
    assert r.qty == 0 and r.reason


def test_tiny_per_unit_risk_rejected_no_overflow():
    opt = Instrument(kind="OPT", symbol="AAPL", multiplier=100)
    r = size_trade(memo("long_call", 1, None, 1e-320), opt, NAV, LIMITS)
    assert r.qty == 0 and r.reason
    r = size_trade(memo("long_call", 1, None, 1e-5), opt, NAV, LIMITS)  # 0.001 USD
    assert r.qty == 0 and "0.01" in r.reason


def test_huge_multiplier_tiny_loss_rejected():
    r = size_trade(memo("long_call", 1, None, 1e-320), Instrument(kind="OPT", symbol="X", multiplier=1e300), NAV, LIMITS)
    assert r.qty == 0 and r.reason


@pytest.mark.parametrize(
    "expr,inst",
    [
        ("stock", MES),
        ("stock", SPREAD),
        ("stock", Instrument(kind="STK", symbol="A", multiplier=100)),
        ("micro_future", STK),
        ("long_call", STK),
        ("long_put", MES),
        ("long_call", SPREAD),
        ("call_debit_spread", Instrument(kind="OPT", symbol="A", multiplier=100)),
        ("put_debit_spread", STK),
    ],
)
def test_kind_expression_mismatch_zero(expr, inst):
    r = size_trade(memo(expr, 100, 95, 0.1), inst, NAV, LIMITS)
    assert r.qty == 0
    assert "match" in r.reason or "multiplier" in r.reason


@pytest.mark.parametrize("kind", ["OPT", "FOP"])
def test_long_option_kinds_ok(kind):
    inst = Instrument(kind=kind, symbol="AAPL", multiplier=100)
    r = size_trade(memo("long_put", 1, None, 0.25), inst, NAV, LIMITS)
    assert r.qty == 2 and r.max_loss_usd == 50.0


def test_penny_stock_max_loss_within_budget():
    r = size_trade(memo(entry=0.10, stop=0.09), STK, NAV, LIMITS)
    assert r.qty > 0 and r.max_loss_usd <= 50.0
    assert r.max_loss_usd == round(r.max_loss_usd, 2)


def test_boundary_exact_budget():
    assert size_trade(memo(entry=100, stop=95), STK, NAV, LIMITS).qty == 10


def test_boundary_float_floor():
    r = size_trade(memo(entry=10.3, stop=10.1), STK, NAV, LIMITS)
    assert r.qty == 97  # raw 250 (50 / 0.2) capped by floor(1000 / 10.3)
    assert r.exposure_usd == round(97 * 10.3, 2)


def test_one_share_exceeds_max_position():
    r = size_trade(memo(entry=1500, stop=1499), STK, NAV, LIMITS)
    assert r.qty == 0 and "max position" in r.reason


def test_zero_max_futures_contracts():
    lim = Limits(max_futures_contracts=0)
    r = size_trade(memo("micro_future", 6000, 5990), MES, NAV, lim)
    assert r.qty == 0 and "max_futures_contracts" in r.reason
