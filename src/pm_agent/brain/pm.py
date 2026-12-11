"""The PM's LLM calls. Each builds a JSON user message (sorted keys, so identical inputs
give identical requests) under a constant system prompt, and returns None on any failure."""

import json
import logging
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, model_validator

from pm_agent.brain import prompts
from pm_agent.brain.client import LLM
from pm_agent.data.backdrop import Backdrop
from pm_agent.models import (
    Portfolio,
    Position,
    RegimeView,
    RiskVerdict,
    ThesisMemo,
)
from pm_agent.screens.momentum import ScreenHit


log = logging.getLogger(__name__)

OPTION_EXPRESSIONS = frozenset(
    {"long_call", "long_put", "call_debit_spread", "put_debit_spread"}
)
# entry (limit premium / net debit per share) vs max_loss_per_unit, relative tolerance.
OPTION_ENTRY_TOLERANCE = 0.25


class ReviewAction(BaseModel):
    action: Literal["hold", "trim", "exit", "adjust_stop"]
    new_stop: float | None
    reason: str

    @model_validator(mode="after")
    def _new_stop_iff_adjust(self) -> "ReviewAction":
        if (self.action == "adjust_stop") != (self.new_stop is not None):
            raise ValueError("new_stop is required iff action == 'adjust_stop'")
        return self


class JournalNote(BaseModel):
    text: str


def _jsonable(x: Any) -> Any:
    if isinstance(x, BaseModel):
        return x.model_dump(mode="json")
    if isinstance(x, ScreenHit):
        return _jsonable(x._asdict())
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted((_jsonable(v) for v in x), key=lambda v: json.dumps(v, default=str))
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (date, datetime)):
        return x.isoformat()
    return x


def _user(payload: dict[str, Any]) -> str:
    return json.dumps(_jsonable(payload), sort_keys=True, default=str)


async def regime(llm: LLM, backdrop: Backdrop, journal: str | None) -> RegimeView | None:
    return await llm.parse(
        system=prompts.REGIME_SYSTEM,
        user=_user({"backdrop": backdrop, "prior_journal": journal}),
        schema=RegimeView,
        effort="low",
    )


async def thesis(
    llm: LLM,
    hit_or_idea: str | ScreenHit,
    context: dict,
    *,
    futures_enabled: bool | None = None,
) -> ThesisMemo | None:
    """``futures_enabled`` defaults to ``context["futures_enabled"]``, else False."""
    ctx = dict(context)
    in_ctx = bool(ctx.pop("futures_enabled", False))
    fe = in_ctx if futures_enabled is None else futures_enabled
    memo = await llm.parse(
        system=prompts.THESIS_SYSTEM,
        user=_user({"idea": hit_or_idea, "context": ctx, "futures_enabled": fe}),
        schema=ThesisMemo,
        effort="high",
    )
    if memo is not None and not _option_prices_consistent(memo):
        log.warning(
            "thesis: %s %s dropped: entry %s inconsistent with max_loss_per_unit %s "
            "(option entry must be the premium / net debit per share)",
            memo.symbol, memo.expression, memo.entry, memo.max_loss_per_unit,
        )
        return None
    return memo


def _option_prices_consistent(memo: ThesisMemo) -> bool:
    """For option expressions, entry is the per-share premium / net debit and should be
    close to max_loss_per_unit; a much larger entry is usually the underlying price."""
    if memo.expression not in OPTION_EXPRESSIONS:
        return True
    e, m = memo.entry, memo.max_loss_per_unit
    if m is None or e <= 0 or m <= 0:
        return False
    return abs(e - m) <= OPTION_ENTRY_TOLERANCE * m


async def risk_officer(
    llm: LLM,
    memo: ThesisMemo,
    pf: Portfolio,
    regime: RegimeView,
    context: dict | None = None,
    *,
    mode: str = "live",
) -> RiskVerdict | None:
    """``context`` may carry earnings dates, bid/ask, spread %, ATR, option open
    interest; the risk officer checks event risk and liquidity against it."""
    return await llm.parse(
        system=prompts.RISK_OFFICER_SYSTEM,
        user=_user({"memo": memo, "book": pf, "regime": regime,
                    "context": context or {}, "mode": mode}),
        schema=RiskVerdict,
        effort="high",
    )


async def review(
    llm: LLM, pos: Position, memo: ThesisMemo, backdrop: Backdrop
) -> ReviewAction | None:
    return await llm.parse(
        system=prompts.REVIEW_SYSTEM,
        user=_user({"position": pos, "memo": memo, "backdrop": backdrop}),
        schema=ReviewAction,
        effort="low",
    )


async def journal(llm: LLM, day_summary: dict) -> str | None:
    out = await llm.parse(
        system=prompts.JOURNAL_SYSTEM,
        user=_user({"day": day_summary}),
        schema=JournalNote,
        effort="low",
    )
    return out.text if out is not None else None
