import math

import numpy as np
import pandas as pd
import pytest

from pm_agent.data.technicals import option_context, snapshot
from tests.bars import make_bars, trend


def test_snapshot_moving_averages_and_distance_in_atr():
    df = make_bars([100.0] * 230 + [110.0] * 20)
    s = snapshot(df)
    assert s["close"] == 110.0
    assert s["ma20"] == pytest.approx(110.0)
    assert s["ma50"] == pytest.approx((30 * 100 + 20 * 110) / 50, abs=0.01)
    assert s["ma200"] == pytest.approx((180 * 100 + 20 * 110) / 200, abs=0.01)
    assert s["close_vs_ma50_atr"] == pytest.approx((110 - s["ma50"]) / s["atr20"], abs=0.01)


def test_snapshot_returns_over_standard_windows():
    closes = trend(250, 0.001)
    s = snapshot(make_bars(closes))
    assert s["ret_1m_pct"] == pytest.approx((closes[-1] / closes[-22] - 1) * 100, abs=0.01)
    assert s["ret_3m_pct"] == pytest.approx((closes[-1] / closes[-64] - 1) * 100, abs=0.01)
    assert s["ret_6m_pct"] == pytest.approx((closes[-1] / closes[-127] - 1) * 100, abs=0.01)
    assert s["ret_12m_pct"] == pytest.approx((closes[-1] / closes[0] - 1) * 100, abs=0.01)


def test_snapshot_returns_are_none_without_enough_history():
    s = snapshot(make_bars(trend(30, 0.001)))
    assert s["ret_1m_pct"] is not None
    assert s["ret_3m_pct"] is None and s["ret_6m_pct"] is None and s["ma200"] is None


def test_snapshot_52w_range_and_recent_lows():
    closes = [100.0] * 200 + [150.0] + [120.0] * 39 + [130.0] * 5 + [125.0] * 5
    df = make_bars(closes, spread=0.0)
    s = snapshot(df)
    assert s["high_52w"] == 150.0 and s["low_52w"] == 100.0
    assert s["pct_off_high"] == pytest.approx((125 / 150 - 1) * 100, abs=0.01)
    assert s["low_10d"] == 125.0
    assert s["low_20d"] == 120.0


def test_snapshot_volume_trend_and_rsi():
    df = make_bars(trend(250, 0.001))
    df.loc[df.index[-20:], "volume"] = 2_000_000.0
    s = snapshot(df)
    assert s["volume_20d_vs_50d"] == pytest.approx(2_000_000 / ((30 * 1e6 + 20 * 2e6) / 50),
                                                   abs=0.01)
    assert 50 < s["rsi14"] <= 100


def test_snapshot_realized_vol_is_annualised():
    rng = np.random.default_rng(0)
    rets = rng.normal(0, 0.01, 250)
    closes = 100 * np.exp(np.cumsum(rets))
    s = snapshot(make_bars(closes))
    assert s["realized_vol_20d_pct"] == pytest.approx(
        np.std(np.diff(np.log(closes))[-20:], ddof=1) * math.sqrt(252) * 100, abs=0.06)
    assert 10 < s["realized_vol_60d_pct"] < 22  # ~1% daily -> ~16% a year


def test_snapshot_price_history_is_compact():
    s = snapshot(make_bars(trend(250, 0.001)))
    assert len(s["closes_60d"]) == 60
    assert s["closes_60d"][-1] == round(s["close"], 2)
    assert 50 <= len(s["weekly_closes_1y"]) <= 53
    assert all(isinstance(x, float) for x in s["weekly_closes_1y"])


def test_snapshot_relative_strength_vs_spx():
    stock = make_bars(trend(250, 0.002))
    spx = make_bars(trend(250, 0.0005))
    s = snapshot(stock, spx=spx)
    spx_6m = (spx["close"].iloc[-1] / spx["close"].iloc[-127] - 1) * 100
    assert s["spx_ret_6m_pct"] == pytest.approx(spx_6m, abs=0.01)
    assert s["rel_strength_6m_pct"] == pytest.approx(s["ret_6m_pct"] - spx_6m, abs=0.01)
    assert s["rel_strength_3m_pct"] > 0


def test_snapshot_without_spx_has_no_relative_strength():
    s = snapshot(make_bars(trend(250, 0.001)))
    assert s["rel_strength_3m_pct"] is None and s["rel_strength_6m_pct"] is None


def test_snapshot_universe_rank_passed_through():
    s = snapshot(make_bars(trend(250, 0.001)), ret_6m_rank_pct=87.5)
    assert s["ret_6m_universe_rank_pct"] == 87.5


def test_snapshot_values_are_json_friendly():
    df = make_bars(trend(250, 0.001))
    df.iloc[-5, df.columns.get_loc("volume")] = np.nan
    s = snapshot(df)
    for k, v in s.items():
        assert v is None or isinstance(v, (int, float, list)), k
        if isinstance(v, float):
            assert math.isfinite(v), k


def test_snapshot_empty_frame_is_empty_dict():
    assert snapshot(pd.DataFrame(columns=["open", "high", "low", "close", "volume"])) == {}


# ---------- option context ----------

from datetime import date  # noqa: E402

from pm_agent.data.technicals import monthly_expiries  # noqa: E402


def test_monthly_expiries_are_third_fridays_in_window():
    exps = [date(2026, 12, 11), date(2026, 12, 18), date(2026, 12, 24),
            date(2027, 1, 15), date(2027, 1, 22), date(2027, 2, 19), date(2027, 3, 19),
            date(2027, 4, 16), date(2027, 6, 18), date(2027, 9, 17)]
    got = monthly_expiries(exps, today=date(2026, 12, 9), min_days=7, max_days=200,
                           limit=4)
    assert got == [date(2026, 12, 18), date(2027, 1, 15), date(2027, 2, 19),
                   date(2027, 3, 19)]


def test_monthly_expiry_moves_to_thursday_before_a_holiday_friday():
    # When the third Friday is an exchange holiday the monthly expires on the Thursday
    # before: a Thursday on the 14th-20th with no Friday expiry the next day counts.
    exps = [date(2027, 6, 17), date(2027, 6, 25)]
    got = monthly_expiries(exps, today=date(2027, 5, 1), min_days=10, max_days=200)
    assert got == [date(2027, 6, 17)]


def test_option_context_lists_strikes_per_expiry_near_price():
    by_exp = {date(2027, 1, 15): [50.0, 80.0, 95.0, 100.0, 105.0, 120.0, 200.0],
              date(2027, 2, 19): [90.0, 100.0, 110.0]}
    ctx = option_context(by_exp, close=100.0, implied_vol_pct=31.2, strike_band_pct=25.0)
    assert ctx["expiries"] == [
        {"expiry": "2027-01-15", "strikes_near_price": [80.0, 95.0, 100.0, 105.0, 120.0]},
        {"expiry": "2027-02-19", "strikes_near_price": [90.0, 100.0, 110.0]},
    ]
    assert ctx["implied_vol_pct"] == 31.2


def test_option_context_unknown_iv_is_flagged():
    ctx = option_context({date(2027, 1, 15): [100.0]}, close=100.0, implied_vol_pct=None)
    assert ctx["implied_vol_pct"] is None
    assert "unknown" in ctx["note"]
