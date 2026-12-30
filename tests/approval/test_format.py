from datetime import UTC, date, datetime

from pm_agent.approval.format import format_proposal
from pm_agent.models import (
    Instrument, OptionLeg, Portfolio, Proposal, RiskVerdict, ThesisMemo,
)

NOW = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)
EXP = date(2027, 1, 15)


def pf(nav=5000.0):
    return Portfolio(nav_usd=nav, start_of_day_nav_usd=nav, high_water_usd=nav,
                     positions=[], as_of=NOW)


def memo(thesis="Line one.\nLine two.\nLine three.\nLine four.\nLine five.\nLine six."):
    return ThesisMemo(symbol="AAPL", thesis=thesis, priced_in="little", catalyst="Q1 earnings",
                      horizon_days=20, expression="stock", entry=100, stop=95,
                      max_loss_per_unit=5, target=115, confidence="medium")


def prop(**kw):
    d = dict(created_at=NOW, kind="entry", instrument=Instrument(kind="STK", symbol="AAPL"),
             side="BUY", qty=5, limit_price=100.0, stop_price=95.0, max_loss_usd=25.0,
             exposure_usd=500.0, memo=memo(),
             verdict=RiskVerdict(decision="pass", reasons=["sized to 0.5%", "liquid", "c", "d"]),
             regime="risk_on")
    d.update(kw)
    return Proposal(**d)


def test_format_contains_max_loss_and_pct():
    text = format_proposal(prop(), pf())
    assert "25.00" in text and "0.50%" in text  # max loss $ and % of NAV
    assert "10.0%" in text  # exposure 500 / 5000
    for s in ("entry", "AAPL", "BUY", "5", "100.00", "95.00", "risk_on", "Q1 earnings",
              "20", "pass", "sized to 0.5%"):
        assert s in text
    assert "Line five." in text and "Line six." not in text


def test_expiry_in_new_york_time():
    text = format_proposal(prop(), pf(), expires_at=datetime(2026, 12, 8, 15, 30, tzinfo=UTC))
    assert "10:30" in text and "ET" in text


def test_option_shows_legs_and_no_stop():
    legs = (OptionLeg(right="C", strike=100, expiry=EXP, ratio=1),
            OptionLeg(right="C", strike=110, expiry=EXP, ratio=-1))
    inst = Instrument(kind="SPREAD", symbol="AAPL", multiplier=100, legs=legs)
    text = format_proposal(prop(instrument=inst, stop_price=None, limit_price=2.5,
                                max_loss_usd=250, exposure_usd=250), pf(50_000))
    assert "2027-01-15" in text and "110" in text
    assert "none — max loss is the premium" in text


def test_truncated_to_telegram_limit():
    text = format_proposal(prop(memo=memo(thesis="x" * 10_000),
                                verdict=RiskVerdict(decision="revise", reasons=["y" * 9000])),
                           pf())
    assert len(text) <= 4096


def test_no_portfolio_or_memo():
    text = format_proposal(prop(memo=None, verdict=None), None)
    assert "n/a" in text and "25.00" in text


def test_fallback_is_labelled():
    assert "fallback" not in format_proposal(prop(), pf()).lower()
    text = format_proposal(prop(fallback=True), pf())
    assert "DAILY FALLBACK" in text and "half size" in text
    assert "time limit" in format_proposal(prop(fallback=True, kind="exit", side="SELL"), pf())
