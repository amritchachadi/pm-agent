import pytest

from pm_agent.screens.momentum import ScreenHit, screen
from tests.bars import make_bars, trend


def _universe_flat_peers():
    return {f"F{i}": make_bars(trend(260, 0.0001 * i)) for i in range(4)}


def test_uptrend_is_momentum():
    bars = _universe_flat_peers()
    bars["UP"] = make_bars(trend(260, 0.006))
    hits = screen(bars)
    up = [h for h in hits if h.symbol == "UP"]
    assert len(up) == 1 and up[0].signal == "momentum"
    assert up[0].score == pytest.approx(bars["UP"]["close"].iloc[-1] / bars["UP"]["close"].iloc[-127] - 1)
    assert up[0].close == bars["UP"]["close"].iloc[-1] and up[0].atr20 > 0
    assert isinstance(up[0], ScreenHit)


def test_downtrend_never_hits():
    bars = _universe_flat_peers()
    bars["DN"] = make_bars(trend(260, -0.004))
    assert all(h.symbol != "DN" for h in screen(bars))


def test_pullback_detected():
    # steady climb then a 12-day dip: close < MA20 but within 1 ATR of it, RSI < 45
    up = trend(250, 0.003)
    dip = [up[-1] * 0.997 ** k for k in range(1, 13)]
    bars = {"PB": make_bars(up + dip)}
    for i in range(4):  # stronger trends take the momentum slots
        bars[f"S{i}"] = make_bars(trend(260, 0.006 + 0.001 * i))
    hits = {h.symbol: h for h in screen(bars)}
    assert hits["PB"].signal == "pullback"
    assert hits["PB"].score > 0  # below MA20, in ATRs
    assert hits["S3"].signal == "momentum"


def test_short_history_skipped_and_top10_cap():
    bars = {"NEW": make_bars(trend(150, 0.01))}
    assert screen(bars) == []
    many = {f"U{i}": make_bars(trend(260, 0.004 + 0.0001 * i)) for i in range(60)}
    hits = screen(many)
    assert 0 < len(hits) <= 10
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
