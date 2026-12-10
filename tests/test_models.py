from datetime import date, datetime, timezone

import pytest

from pm_agent.models import Instrument, OptionLeg, Proposal, Quote, ThesisMemo


def now() -> datetime:
    return datetime(2026, 12, 8, 15, 0, tzinfo=timezone.utc)


def make_proposal(**kw) -> Proposal:
    base = dict(
        created_at=now(),
        kind="entry",
        instrument=Instrument(kind="STK", symbol="AAPL"),
        side="BUY",
        qty=10,
        limit_price=100.0,
        stop_price=95.0,
        max_loss_usd=50.0,
        exposure_usd=1000.0,
        memo=None,
        verdict=None,
        regime="neutral",
    )
    base.update(kw)
    return Proposal(**base)


def test_quote_mid_none_on_missing_side():
    assert Quote(bid=None, ask=10, last=9.9, ts=now()).mid is None
    assert Quote(bid=float("nan"), ask=10, last=None, ts=now()).mid is None
    assert Quote(bid=10, ask=None, last=None, ts=now()).mid is None
    assert Quote(bid=0, ask=10, last=None, ts=now()).mid is None
    assert Quote(bid=-1, ask=10, last=None, ts=now()).mid is None


def test_quote_mid():
    assert Quote(bid=9.9, ask=10.1, last=None, ts=now()).mid == pytest.approx(10.0)


def test_order_ref_derived_from_id():
    p = make_proposal()
    assert p.order_ref == f"pm-{p.id}"
    assert len(p.id) == 32
    assert make_proposal().id != p.id


def test_order_ref_survives_json_roundtrip():
    p = make_proposal(
        instrument=Instrument(
            kind="SPREAD",
            symbol="SPY",
            multiplier=100,
            legs=(OptionLeg(right="C", strike=500, expiry=date(2027, 1, 15), ratio=1),),
        )
    )
    back = Proposal.model_validate_json(p.model_dump_json())
    assert back == p
    assert back.order_ref == f"pm-{p.id}"
    assert '"order_ref"' in p.model_dump_json()


def test_order_ref_not_independently_settable():
    p = make_proposal(order_ref="pm-bogus")
    assert p.order_ref == f"pm-{p.id}"


def test_thesis_memo_schema_generates():
    schema = ThesisMemo.model_json_schema()
    assert "option_legs" in schema["properties"]
