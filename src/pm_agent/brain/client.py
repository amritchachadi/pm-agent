"""Claude client behind a small ``LLM`` protocol.

``ClaudeLLM.parse`` never raises: refusals, truncation, API errors, validation errors and
a spent daily token budget all return None (logged with the request id when there is one).
"""

import logging
from collections.abc import Callable
from datetime import date, datetime
from typing import Any, Literal, Protocol, TypeVar
from zoneinfo import ZoneInfo

import anthropic
from pydantic import BaseModel, ValidationError

from pm_agent.config import Settings
from pm_agent.store import Store

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

MODEL = "claude-opus-5-5"
MAX_TOKENS = 16000
BETAS = ["server-side-fallback-2026-07-01"]
NY = ZoneInfo("America/New_York")


class LLM(Protocol):
    async def parse(
        self, *, system: str, user: str, schema: type[T], effort: Literal["low", "high"]
    ) -> T | None: ...


def _today_ny() -> date:
    return datetime.now(NY).date()


def _tokens(usage: Any) -> int:
    if usage is None:
        return 0
    n = 0
    for f in ("input_tokens", "output_tokens", "cache_read_input_tokens",
              "cache_creation_input_tokens"):
        n += int(getattr(usage, f, 0) or 0)
    return n


class ClaudeLLM:
    """``client`` defaults to ``anthropic.AsyncAnthropic()`` (ANTHROPIC_API_KEY or an
    ``ant auth login`` profile). ``today`` is the budget day (America/New_York)."""

    def __init__(
        self,
        store: Store,
        settings: Settings,
        client: Any | None = None,
        today: Callable[[], date] = _today_ny,
    ) -> None:
        self._store = store
        self._budget = settings.mandate.llm_daily_token_budget
        self._client = client if client is not None else anthropic.AsyncAnthropic()
        self._today = today

    async def parse(
        self, *, system: str, user: str, schema: type[T], effort: Literal["low", "high"]
    ) -> T | None:
        try:
            day = self._today()
            used = self._store.llm_tokens_today(day)
        except Exception:  # noqa: BLE001 - parse must never raise
            log.exception("llm: cannot read token budget; skipping %s", schema.__name__)
            return None
        if used >= self._budget:
            log.warning("llm: daily token budget spent (%d >= %d); skipping %s",
                        used, self._budget, schema.__name__)
            return None
        try:
            resp = await self._client.beta.messages.parse(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=[{"type": "text", "text": system,
                         "cache_control": {"type": "ephemeral"}}],
                messages=[{"role": "user", "content": user}],
                output_format=schema,
                output_config={"effort": effort},
                betas=BETAS,
                fallbacks="default",
            )
        except anthropic.BadRequestError as e:
            return self._api_error("bad request", schema, e)
        except anthropic.AuthenticationError as e:
            return self._api_error("authentication failed", schema, e)
        except anthropic.PermissionDeniedError as e:
            return self._api_error("permission denied", schema, e)
        except anthropic.NotFoundError as e:
            return self._api_error("not found", schema, e)
        except anthropic.RateLimitError as e:
            return self._api_error("rate limited", schema, e)
        except anthropic.APIStatusError as e:
            return self._api_error(f"status {e.status_code}", schema, e)
        except anthropic.APIConnectionError as e:
            return self._api_error("connection error", schema, e)
        except ValidationError as e:
            log.warning("llm: %s output failed validation: %d errors",
                        schema.__name__, e.error_count())
            return None
        except Exception:  # noqa: BLE001 - parse must never raise
            log.exception("llm: unexpected error for %s", schema.__name__)
            return None

        rid = getattr(resp, "_request_id", None)
        n = _tokens(getattr(resp, "usage", None))
        if n:
            try:
                self._store.add_llm_tokens(day, n)
            except Exception:  # noqa: BLE001 - parse must never raise
                log.exception("llm: failed to record %d tokens", n)

        stop = getattr(resp, "stop_reason", None)
        if stop == "refusal":
            details = getattr(resp, "stop_details", None)
            log.warning("llm: %s refused (category=%s) request_id=%s", schema.__name__,
                        getattr(details, "category", None), rid)
            return None
        if stop == "max_tokens":
            log.warning("llm: %s hit max_tokens request_id=%s", schema.__name__, rid)
            return None
        out = getattr(resp, "parsed_output", None)
        if not isinstance(out, schema):
            log.warning("llm: %s missing/invalid parsed output (stop=%s) request_id=%s",
                        schema.__name__, stop, rid)
            return None
        return out

    @staticmethod
    def _api_error(kind: str, schema: type, e: Exception) -> None:
        rid = getattr(e, "request_id", None)  # APIStatusError only; None on connection
        # The API's own message says why (e.g. "credit balance is too low"); one line, capped.
        msg = " ".join(str(getattr(e, "message", "") or e).split())[:300]
        log.warning("llm: %s for %s: %s: %s request_id=%s", kind, schema.__name__,
                    type(e).__name__, msg, rid)
