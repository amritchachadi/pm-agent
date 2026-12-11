"""Brain tests: a fake AsyncAnthropic-like client and a FakeLLM. No network."""

import json
from datetime import UTC, date, datetime
from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import pytest

from pm_agent.brain import pm, prompts
from pm_agent.brain.client import MODEL, ClaudeLLM
from pm_agent.brain.pm import ReviewAction
from pm_agent.config import Limits, Mandate, Schedule, Settings
from pm_agent.data.backdrop import Backdrop
from pm_agent.models import (
    Instrument,
    Portfolio,
    Position,
    RegimeView,
    RiskVerdict,
    ThesisMemo,
)
from pm_agent.screens.momentum import ScreenHit
from pm_agent.store import Store

TODAY = date(2026, 12, 8)


# ---------- fakes ----------


def _resp(parsed=None, stop_reason="end_turn", inp=100, out=50, cache_read=0,
          cache_create=0, stop_details=None):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=stop_details,
        parsed_output=parsed,
        usage=SimpleNamespace(
            input_tokens=inp,
            output_tokens=out,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_create,
        ),
        _request_id="req_test",
    )


class FakeMessages:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    async def parse(self, **kw):
        self.calls.append(kw)
        r = self.responses.pop(0)
        if isinstance(r, BaseException):
            raise r
        return r


class FakeClient:
    def __init__(self, *responses):
        self.messages_ = FakeMessages(responses)
        self.beta = SimpleNamespace(messages=self.messages_)


class FakeLLM:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls: list[dict] = []

    async def parse(self, *, system, user, schema, effort):
        self.calls.append(dict(system=system, user=user, schema=schema, effort=effort))
        return self.outputs.pop(0) if self.outputs else None


def settings(budget=1_000_000) -> Settings:
    return Settings(
        mandate=Mandate(llm_daily_token_budget=budget),
        limits=Limits(),
        schedule=Schedule(),
        watchlist=[],
    )


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def llm_with(store, client, budget=1_000_000):
    return ClaudeLLM(store, settings(budget), client=client, today=lambda: TODAY)


def memo(**kw) -> ThesisMemo:
    d = dict(
        symbol="AAPL", thesis="t", priced_in="p", catalyst="c", horizon_days=20,
        expression="stock", entry=200.0, stop=190.0, max_loss_per_unit=None,
        target=230.0, confidence="medium",
    )
    d.update(kw)
    return ThesisMemo(**d)


def backdrop() -> Backdrop:
    return Backdrop(
        vix=None, us2y=None, us10y=4.2, dxy=None, spx_close=6000.0, spx_ma50=5900.0,
        spx_ma200=5600.0, breadth_above_ma50_pct=None, econ_events=["CPI 08:30"],
        earnings={"AAPL": date(2026, 12, 18)},
    )


def portfolio() -> Portfolio:
    return Portfolio(
        nav_usd=10_000, start_of_day_nav_usd=10_000, high_water_usd=10_000,
        positions=[Position(instrument=Instrument(kind="STK", symbol="MSFT"), qty=5,
                            avg_cost=400, market_value_usd=2000, risk_usd=100)],
        as_of=datetime(2026, 12, 8, 14, 0, tzinfo=UTC),
    )


# ---------- ClaudeLLM ----------


async def test_refusal_returns_none(store):
    c = FakeClient(_resp(parsed=memo(), stop_reason="refusal",
                         stop_details=SimpleNamespace(category="cyber")))
    out = await llm_with(store, c).parse(system="S", user="{}", schema=ThesisMemo,
                                         effort="high")
    assert out is None
    assert len(c.messages_.calls) == 1


async def test_max_tokens_returns_none(store):
    c = FakeClient(_resp(parsed=memo(), stop_reason="max_tokens"))
    assert await llm_with(store, c).parse(system="S", user="{}", schema=ThesisMemo,
                                          effort="high") is None


async def test_budget_exhausted_skips_call(store):
    store.add_llm_tokens(TODAY, 500)
    c = FakeClient(_resp(parsed=memo()))
    out = await llm_with(store, c, budget=500).parse(system="S", user="{}",
                                                     schema=ThesisMemo, effort="low")
    assert out is None
    assert c.messages_.calls == []


async def test_tokens_recorded(store):
    c = FakeClient(_resp(parsed=memo(), inp=100, out=50, cache_read=1000,
                         cache_create=20))
    out = await llm_with(store, c).parse(system="S", user="{}", schema=ThesisMemo,
                                         effort="high")
    assert out == memo()
    assert store.llm_tokens_today(TODAY) == 1170


async def test_tokens_recorded_on_refusal(store):
    c = FakeClient(_resp(stop_reason="refusal", inp=10, out=5))
    await llm_with(store, c).parse(system="S", user="{}", schema=ThesisMemo, effort="low")
    assert store.llm_tokens_today(TODAY) == 15


async def test_request_shape(store):
    c = FakeClient(_resp(parsed=memo()))
    await llm_with(store, c).parse(system="SYS", user='{"a": 1}', schema=ThesisMemo,
                                   effort="high")
    kw = c.messages_.calls[0]
    assert kw["model"] == MODEL == "claude-opus-5-5"
    assert kw["max_tokens"] == 16000
    assert kw["system"] == [{"type": "text", "text": "SYS",
                             "cache_control": {"type": "ephemeral"}}]
    assert kw["messages"] == [{"role": "user", "content": '{"a": 1}'}]
    assert kw["output_format"] is ThesisMemo
    assert kw["output_config"] == {"effort": "high"}
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["fallbacks"] == "default"
    for banned in ("thinking", "temperature", "top_p", "top_k"):
        assert banned not in kw


def _api_errors():
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    def st(cls, code):
        return cls("boom", response=httpx.Response(code, request=req), body=None)
    return [
        st(anthropic.BadRequestError, 400),
        st(anthropic.AuthenticationError, 401),
        st(anthropic.PermissionDeniedError, 403),
        st(anthropic.NotFoundError, 404),
        st(anthropic.RateLimitError, 429),
        st(anthropic.InternalServerError, 500),
        anthropic.APIConnectionError(request=req),
    ]


@pytest.mark.parametrize("err", _api_errors(), ids=lambda e: type(e).__name__)
async def test_api_errors_return_none(store, err):
    c = FakeClient(err)
    assert await llm_with(store, c).parse(system="S", user="{}", schema=ThesisMemo,
                                          effort="low") is None


async def test_api_error_log_includes_the_api_message(store, caplog):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    msg = "Your credit balance is too low to access the Anthropic API."
    err = anthropic.BadRequestError(msg, response=httpx.Response(400, request=req),
                                    body=None)
    with caplog.at_level("WARNING", logger="pm_agent.brain.client"):
        await llm_with(store, FakeClient(err)).parse(
            system="S", user="{}", schema=ThesisMemo, effort="low")
    assert msg in caplog.text


async def test_api_error_log_message_is_one_bounded_line(store, caplog):
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    err = anthropic.BadRequestError("x" * 2000 + "\nsecond line",
                                    response=httpx.Response(400, request=req), body=None)
    with caplog.at_level("WARNING", logger="pm_agent.brain.client"):
        await llm_with(store, FakeClient(err)).parse(
            system="S", user="{}", schema=ThesisMemo, effort="low")
    (rec,) = [r for r in caplog.records if r.name == "pm_agent.brain.client"]
    line = rec.getMessage()
    assert "\n" not in line and len(line) < 600


async def test_validation_error_returns_none(store):
    from pydantic import ValidationError
    try:
        ThesisMemo.model_validate({})
    except ValidationError as e:
        err = e
    c = FakeClient(err)
    assert await llm_with(store, c).parse(system="S", user="{}", schema=ThesisMemo,
                                          effort="low") is None


async def test_missing_or_wrong_parsed_output_returns_none(store):
    c = FakeClient(_resp(parsed=None), _resp(parsed=RegimeView(regime="neutral",
                                                               summary="s", key_risks=[])))
    llm = llm_with(store, c)
    assert await llm.parse(system="S", user="{}", schema=ThesisMemo, effort="low") is None
    assert await llm.parse(system="S", user="{}", schema=ThesisMemo, effort="low") is None


# ---------- PM calls ----------


async def test_system_prompt_is_static():
    f = FakeLLM(None, None)
    await pm.thesis(f, "AAPL momentum", {"close": 200.0})
    await pm.thesis(f, "NVDA pullback", {"close": 150.0, "futures_enabled": True})
    a, b = f.calls
    assert a["system"] == b["system"] == prompts.THESIS_SYSTEM
    assert a["user"] != b["user"]


async def test_thesis_call():
    f = FakeLLM(memo())
    hit = ScreenHit("AAPL", "momentum", 1.2, 200.0, 4.0)
    out = await pm.thesis(f, hit, {"z": 1, "a": 2}, futures_enabled=False)
    assert out == memo()
    call = f.calls[0]
    assert call["schema"] is ThesisMemo and call["effort"] == "high"
    data = json.loads(call["user"])
    assert data["futures_enabled"] is False
    assert data["idea"]["symbol"] == "AAPL"
    assert call["user"] == json.dumps(data, sort_keys=True)  # stable key order


def test_thesis_prompt_states_mandate():
    s = prompts.THESIS_SYSTEM.lower()
    for needle in ("quantity", "long-only", "debit spread", "futures_enabled",
                   "limit", "invalidation", "max_loss_per_unit"):
        assert needle in s, needle


def test_thesis_prompt_ties_option_cost_to_risk_budget():
    s = prompts.THESIS_SYSTEM
    assert "risk_budget_usd" in s and "max_position_usd" in s
    assert "100" in s  # premium per contract = price x 100


def test_risk_prompt_argues_against():
    s = prompts.RISK_OFFICER_SYSTEM.lower()
    for needle in ("crowd", "earnings", "correlat", "liquidity", "reject"):
        assert needle in s, needle
    assert prompts.RISK_OFFICER_SYSTEM != prompts.THESIS_SYSTEM


def test_prompts_have_no_volatile_content():
    import re
    for p in (prompts.REGIME_SYSTEM, prompts.THESIS_SYSTEM, prompts.RISK_OFFICER_SYSTEM,
              prompts.REVIEW_SYSTEM, prompts.JOURNAL_SYSTEM):
        assert not re.search(r"\d{4}-\d{2}-\d{2}", p)
        assert "{" not in p  # no format placeholders


async def test_regime_call():
    rv = RegimeView(regime="risk_on", summary="s", key_risks=["k"])
    f = FakeLLM(rv)
    assert await pm.regime(f, backdrop(), "yesterday notes") == rv
    c = f.calls[0]
    assert c["system"] == prompts.REGIME_SYSTEM and c["effort"] == "low"
    assert c["schema"] is RegimeView
    data = json.loads(c["user"])
    assert data["backdrop"]["vix"] is None
    assert data["prior_journal"] == "yesterday notes"


async def test_risk_officer_call():
    v = RiskVerdict(decision="reject", reasons=["earnings inside horizon"])
    f = FakeLLM(v)
    rv = RegimeView(regime="neutral", summary="s", key_risks=[])
    assert await pm.risk_officer(f, memo(), portfolio(), rv) == v
    c = f.calls[0]
    assert c["system"] == prompts.RISK_OFFICER_SYSTEM and c["effort"] == "high"
    assert c["schema"] is RiskVerdict
    data = json.loads(c["user"])
    assert data["memo"]["symbol"] == "AAPL"
    assert data["book"]["positions"][0]["instrument"]["symbol"] == "MSFT"


async def test_review_call():
    a = ReviewAction(action="adjust_stop", new_stop=195.0, reason="raise stop")
    f = FakeLLM(a)
    pos = portfolio().positions[0]
    assert await pm.review(f, pos, memo(symbol="MSFT"), backdrop()) == a
    c = f.calls[0]
    assert c["system"] == prompts.REVIEW_SYSTEM and c["schema"] is ReviewAction
    assert c["effort"] == "low"


async def test_journal_call():
    f = FakeLLM(pm.JournalNote(text="lessons"))
    assert await pm.journal(f, {"pnl": 12.5}) == "lessons"
    c = f.calls[0]
    assert c["system"] == prompts.JOURNAL_SYSTEM and c["effort"] == "low"


async def test_pm_calls_propagate_none():
    f = FakeLLM()
    assert await pm.journal(f, {}) is None
    assert await pm.regime(f, backdrop(), None) is None


async def test_nested_context_serialised():
    f = FakeLLM(None)
    rv = RegimeView(regime="neutral", summary="s", key_risks=[])
    await pm.thesis(f, "idea", {"regime": rv, "earnings": {"AAPL": date(2026, 12, 18)},
                                "hits": [ScreenHit("A", "pullback", 1.0, 2.0, 0.1)],
                                "futures_enabled": True})
    data = json.loads(f.calls[0]["user"])
    assert data["futures_enabled"] is True and "futures_enabled" not in data["context"]
    assert data["context"]["regime"]["regime"] == "neutral"
    assert data["context"]["earnings"] == {"AAPL": "2026-12-18"}
    assert data["context"]["hits"][0]["symbol"] == "A"


# ---------- review fixes ----------

ALL_PROMPTS = ("REGIME_SYSTEM", "THESIS_SYSTEM", "RISK_OFFICER_SYSTEM", "REVIEW_SYSTEM",
               "JOURNAL_SYSTEM")


@pytest.mark.parametrize("name", ALL_PROMPTS)
def test_every_prompt_treats_user_json_as_data(name):
    assert prompts.UNTRUSTED_DATA in getattr(prompts, name)


def test_risk_officer_prompt_injection_and_unverified():
    s = prompts.RISK_OFFICER_SYSTEM
    assert "counts toward reject" in s
    assert "unverified" in s and "open interest" in s


def test_thesis_prompt_defines_option_price_fields():
    s = prompts.THESIS_SYSTEM
    assert "net debit (spread) PER SHARE" in s
    assert "UNDERLYING price at which the thesis is invalidated" in s
    assert "UNDERLYING target price" in s
    assert "micro_future (both long only)" in s


def test_regime_prompt_no_slope_claim():
    assert "rising" not in prompts.REGIME_SYSTEM


def opt_memo(**kw):
    d = dict(expression="call_debit_spread", entry=2.10, stop=185.0,
             max_loss_per_unit=2.0, target=215.0)
    d.update(kw)
    return memo(**d)


@pytest.mark.parametrize("kw", [
    {},                                              # within 25%
    {"expression": "long_call", "entry": 2.5},       # exactly 25% above
    {"expression": "long_put", "entry": 1.5},        # exactly 25% below
])
async def test_thesis_option_prices_ok(kw):
    m = opt_memo(**kw)
    assert await pm.thesis(FakeLLM(m), "idea", {}) == m


@pytest.mark.parametrize("kw", [
    {"entry": 200.0},                                # underlying price in entry
    {"entry": 2.6},                                  # >25% off
    {"entry": 1.4},
    {"max_loss_per_unit": None},
    {"entry": 0.0, "max_loss_per_unit": 0.0},
    {"entry": -1.0, "max_loss_per_unit": -1.0},
    {"expression": "put_debit_spread", "entry": 180.0},
])
async def test_thesis_option_prices_inconsistent_dropped(kw):
    assert await pm.thesis(FakeLLM(opt_memo(**kw)), "idea", {}) is None


async def test_thesis_stock_not_price_checked():
    m = memo(entry=200.0, max_loss_per_unit=None)
    assert await pm.thesis(FakeLLM(m), "idea", {}) == m


async def test_risk_officer_context_in_user_json():
    f = FakeLLM(None)
    rv = RegimeView(regime="neutral", summary="s", key_risks=[])
    ctx = {"earnings": {"AAPL": date(2026, 12, 18)}, "bid": 1.9, "ask": 2.1,
           "spread_pct": 10.0, "atr20": 4.0, "open_interest": 800}
    await pm.risk_officer(f, memo(), portfolio(), rv, ctx)
    data = json.loads(f.calls[0]["user"])
    assert data["context"] == {"earnings": {"AAPL": "2026-12-18"}, "bid": 1.9,
                               "ask": 2.1, "spread_pct": 10.0, "atr20": 4.0,
                               "open_interest": 800}
    await pm.risk_officer(f, memo(), portfolio(), rv)
    assert json.loads(f.calls[1]["user"])["context"] == {}


@pytest.mark.parametrize("kw", [
    {"action": "adjust_stop", "new_stop": None},
    {"action": "hold", "new_stop": 195.0},
    {"action": "exit", "new_stop": 1.0},
])
def test_review_action_new_stop_iff_adjust(kw):
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        ReviewAction(reason="r", **kw)


def test_review_action_valid():
    assert ReviewAction(action="trim", new_stop=None, reason="r").new_stop is None
    assert ReviewAction(action="adjust_stop", new_stop=1.0, reason="r").new_stop == 1.0


async def test_review_action_invalid_output_returns_none(store):
    from pydantic import ValidationError
    try:
        ReviewAction.model_validate({"action": "adjust_stop", "new_stop": None,
                                     "reason": "r"})
    except ValidationError as e:
        err = e
    c = FakeClient(err)
    assert await llm_with(store, c).parse(system="S", user="{}", schema=ReviewAction,
                                          effort="low") is None


async def test_set_serialised_sorted():
    f = FakeLLM(None)
    await pm.thesis(f, "idea", {"tags": {"b", "c", "a"}})
    await pm.thesis(f, "idea", {"tags": {"c", "a", "b"}})
    assert json.loads(f.calls[0]["user"])["context"]["tags"] == ["a", "b", "c"]
    assert f.calls[0]["user"] == f.calls[1]["user"]


async def test_generic_exception_returns_none(store):
    c = FakeClient(RuntimeError("boom"))
    assert await llm_with(store, c).parse(system="S", user="{}", schema=ThesisMemo,
                                          effort="low") is None


async def test_store_failures_never_raise(store):
    class BadStore:
        def llm_tokens_today(self, d):
            raise RuntimeError("db locked")

    c = FakeClient(_resp(parsed=memo()))
    llm = ClaudeLLM(BadStore(), settings(), client=c, today=lambda: TODAY)
    assert await llm.parse(system="S", user="{}", schema=ThesisMemo, effort="low") is None
    assert c.messages_.calls == []

    class WriteFails:
        def llm_tokens_today(self, d):
            return 0

        def add_llm_tokens(self, d, n):
            raise RuntimeError("disk full")

    c = FakeClient(_resp(parsed=memo()))
    llm = ClaudeLLM(WriteFails(), settings(), client=c, today=lambda: TODAY)
    assert await llm.parse(system="S", user="{}", schema=ThesisMemo,
                           effort="low") == memo()


async def test_today_failure_never_raises(store):
    def boom():
        raise RuntimeError("tz")

    c = FakeClient(_resp(parsed=memo()))
    llm = ClaudeLLM(store, settings(), client=c, today=boom)
    assert await llm.parse(system="S", user="{}", schema=ThesisMemo, effort="low") is None


async def test_futures_kw_overrides_context():
    f = FakeLLM(None, None)
    await pm.thesis(f, "idea", {"futures_enabled": True}, futures_enabled=False)
    await pm.thesis(f, "idea", {"futures_enabled": False}, futures_enabled=True)
    a, b = (json.loads(c["user"]) for c in f.calls)
    assert a["futures_enabled"] is False and "futures_enabled" not in a["context"]
    assert b["futures_enabled"] is True


def test_thesis_prompt_describes_the_context_it_gets():
    s = prompts.THESIS_SYSTEM
    for field in ("technicals", "closes_60d", "low_20d", "rel_strength", "options",
                  "strikes_near_price", "implied_vol_pct"):
        assert field in s, field
    assert "recent price data" not in s  # the old, untrue promise
    assert "monthly" in s and "its own" in s  # strikes are listed per expiry


def test_journal_prompt_never_invents_holdings():
    s = prompts.JOURNAL_SYSTEM.lower()
    assert "complete record" in s  # positions and fills come from the broker
    assert "never infer" in s
    assert "fees" in s and "currency" in s  # NAV drift with no positions


def test_regime_prompt_does_not_halt_on_journal_speculation():
    s = prompts.REGIME_SYSTEM.lower()
    assert "reconciled" in s and "speculation" in s


def test_risk_prompt_has_paper_mode_allowance():
    s = prompts.RISK_OFFICER_SYSTEM.lower()
    assert "mode is paper" in s and "risk_off" in s
    assert "live" in s  # the allowance is paper-only


async def test_risk_officer_sends_mode():
    f = FakeLLM(RiskVerdict(decision="pass", reasons=[]))
    rv = RegimeView(regime="risk_off", summary="s", key_risks=[])
    await pm.risk_officer(f, memo(), portfolio(), rv, mode="paper")
    assert json.loads(f.calls[0]["user"])["mode"] == "paper"
