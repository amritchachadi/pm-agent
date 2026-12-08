"""The PM's LLM calls. Each builds a JSON user message (sorted keys, so identical inputs
give identical requests) under a constant system prompt, and returns None on any failure."""

import json
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel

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


class ReviewAction(BaseModel):
    action: Literal["hold", "trim", "exit", "adjust_stop"]
    new_stop: float | None
    reason: str


class JournalNote(BaseModel):
    text: str


def _jsonable(x: Any) -> Any:
    if isinstance(x, BaseModel):
        return x.model_dump(mode="json")
    if isinstance(x, ScreenHit):
        return _jsonable(x._asdict())
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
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
    return await llm.parse(
        system=prompts.THESIS_SYSTEM,
        user=_user({"idea": hit_or_idea, "context": ctx, "futures_enabled": fe}),
        schema=ThesisMemo,
        effort="high",
    )


async def risk_officer(
    llm: LLM, memo: ThesisMemo, pf: Portfolio, regime: RegimeView
) -> RiskVerdict | None:
    return await llm.parse(
        system=prompts.RISK_OFFICER_SYSTEM,
        user=_user({"memo": memo, "book": pf, "regime": regime}),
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
