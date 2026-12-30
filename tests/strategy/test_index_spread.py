"""The index spread rule: which expiry and which strikes (spec 2026-12-16 §5)."""

from datetime import date, timedelta

import pytest

from pm_agent.strategy.index_spread import target_expiry, target_strikes

TODAY = date(2026, 12, 16)


def d(n: int) -> date:
    return TODAY + timedelta(days=n)


def test_expiry_closest_to_91_days():
    assert target_expiry([d(30), d(80), d(93), d(100)], TODAY) == d(93)


def test_expiry_tie_takes_the_earlier():
    assert target_expiry([d(94), d(88)], TODAY) == d(88)


@pytest.mark.parametrize("n, ok", [(74, False), (75, True), (110, True), (111, False)])
def test_expiry_range_is_75_to_110_inclusive(n, ok):
    assert target_expiry([d(n)], TODAY) == (d(n) if ok else None)


def test_no_expiries():
    assert target_expiry([], TODAY) is None


def test_three_wide_pair_centred_nearest_spot():
    assert target_strikes([float(k) for k in range(650, 730)], 689.4) == (688.0, 691.0)


def test_only_five_dollar_strikes_gives_five_wide():
    assert target_strikes([float(k) for k in range(600, 800, 5)], 689.4) == (685.0, 690.0)


def test_next_wider_width_is_preferred_over_five():
    # 4-wide pairs exist, 3-wide ones do not
    assert target_strikes([684.0, 688.0, 692.0, 693.0], 689.4) == (688.0, 692.0)


def test_no_pair_within_five_dollars():
    assert target_strikes([670.0, 680.0, 690.0, 700.0], 689.4) is None


def test_pair_too_far_from_spot_is_refused():
    assert target_strikes([700.0, 703.0], 689.4) is None


@pytest.mark.parametrize("spot", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_spot_gives_no_trade(spot):
    assert target_strikes([688.0, 691.0], spot) is None
