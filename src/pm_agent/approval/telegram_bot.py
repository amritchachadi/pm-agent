"""Telegram front end (spec §7): proposal messages with Approve/Reject buttons and the
owner commands. Every handler is restricted to the configured chat ID.

The bot token is never logged: httpx/PTB request logging (which includes the token in
the URL) is raised to WARNING on start.
"""

import logging
import re
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING

from pydantic import SecretStr
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    filters,
)

from pm_agent.approval.format import format_proposal, truncate
from pm_agent.models import Portfolio, Proposal

if TYPE_CHECKING:
    from pm_agent.approval.lifecycle import Approvals

log = logging.getLogger(__name__)

COMMANDS = ("status", "positions", "halt", "resume", "journal")
_CALLBACK_RE = re.compile(r"^(ap|rj):([A-Za-z0-9_-]{1,60})$")
_OUTCOMES = {
    "approved": "APPROVED — sending to execution",
    "rejected": "REJECTED",
    "ignored": "No action (already decided, expired or unknown)",
    "requoted": "Price moved beyond tolerance — requoted, see the new proposal",
    "blocked": "BLOCKED by hard limits — see the message with reasons",
    "expired": "EXPIRED — nothing was done",
    "error": "ERROR — nothing approved; check logs",
}

__all__ = ["TelegramNotifier", "callback_data", "parse_callback", "is_owner_chat",
           "outcome_text", "truncate"]


def callback_data(proposal_id: str, approve: bool) -> str:
    return f"{'ap' if approve else 'rj'}:{proposal_id}"


def parse_callback(data: str | None) -> tuple[str, bool] | None:
    """``(proposal_id, approve)`` for ``ap:<id>`` / ``rj:<id>``, else None."""
    if not data:
        return None
    m = _CALLBACK_RE.match(data)
    if m is None:
        return None
    return m.group(2), m.group(1) == "ap"


def is_owner_chat(chat_id: int | None, owner_chat_id: int) -> bool:
    return chat_id is not None and chat_id == owner_chat_id


def outcome_text(outcome: str) -> str:
    return _OUTCOMES.get(outcome, outcome)


def keyboard(proposal_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[
        InlineKeyboardButton("Approve", callback_data=callback_data(proposal_id, True)),
        InlineKeyboardButton("Reject", callback_data=callback_data(proposal_id, False)),
    ]])


class TelegramNotifier:
    """Implements ``Notifier``. Call ``attach(approvals)`` before ``start()``."""

    def __init__(
        self,
        token: SecretStr,
        chat_id: int,
        commands: dict[str, Callable[[], Awaitable[str]]],
        portfolio_fn: Callable[[], Awaitable[Portfolio]],
    ) -> None:
        unknown = set(commands) - set(COMMANDS)
        if unknown:
            raise ValueError(f"unknown commands: {sorted(unknown)}")
        self._chat_id = chat_id
        self._commands = commands
        self._portfolio_fn = portfolio_fn
        self._approvals: Approvals | None = None
        self._app: Application = ApplicationBuilder().token(token.get_secret_value()).build()
        owner = filters.Chat(chat_id=chat_id)
        for name in COMMANDS:
            if name in commands:
                self._app.add_handler(CommandHandler(name, self._command, filters=owner))
        self._app.add_handler(CallbackQueryHandler(self._on_callback, pattern=_CALLBACK_RE, block=False))
        self._app.add_error_handler(self._on_error)

    def attach(self, approvals: "Approvals") -> None:
        self._approvals = approvals

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        # httpx logs request URLs at INFO, and the URL contains the bot token.
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        await self._app.initialize()
        await self._app.start()
        assert self._app.updater is not None
        await self._app.updater.start_polling(
            allowed_updates=["message", "callback_query"], drop_pending_updates=True
        )

    async def stop(self) -> None:
        if self._app.updater is not None and self._app.updater.running:
            await self._app.updater.stop()
        if self._app.running:
            await self._app.stop()
        await self._app.shutdown()

    # -- Notifier ------------------------------------------------------------

    async def send(self, text: str) -> None:
        await self._app.bot.send_message(chat_id=self._chat_id, text=truncate(text))

    async def send_proposal(self, p: Proposal) -> None:
        try:
            pf: Portfolio | None = await self._portfolio_fn()
        except Exception:
            log.exception("portfolio unavailable while formatting proposal %s", p.id)
            pf = None
        expires = self._approvals.expires_at(p) if self._approvals is not None else None
        text = format_proposal(p, pf, expires_at=expires)
        await self._app.bot.send_message(chat_id=self._chat_id, text=text,
                                         reply_markup=keyboard(p.id))

    # -- handlers ------------------------------------------------------------

    async def _command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        chat = update.effective_chat
        msg = update.effective_message
        if msg is None or not is_owner_chat(chat.id if chat else None, self._chat_id):
            return
        name = (msg.text or "").split()[0].lstrip("/").split("@")[0].lower()
        fn = self._commands.get(name)
        if fn is None:
            return
        try:
            reply = await fn()
        except Exception as e:
            log.exception("/%s failed", name)
            reply = f"/{name} failed: {type(e).__name__}: {e}"
        await msg.reply_text(truncate(reply))

    async def _on_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if query is None:
            return
        message = query.message
        chat_id = message.chat.id if message is not None else None
        user_id = query.from_user.id if query.from_user is not None else None
        # Private owner chat: the tapping user's id equals the chat id. Require both.
        if not (is_owner_chat(chat_id, self._chat_id) and is_owner_chat(user_id, self._chat_id)):
            log.warning("callback from foreign chat ignored")
            return  # don't even answer: no information to strangers
        parsed = parse_callback(query.data)
        if parsed is None or self._approvals is None:
            await query.answer("Not available")
            return
        proposal_id, approve = parsed
        await query.answer("Approving…" if approve else "Rejecting…")
        try:
            outcome: str = await self._approvals.on_decision(proposal_id, approve, chat_id)  # type: ignore[arg-type]
        except Exception:
            log.exception("decision on %s failed", proposal_id)
            outcome = "error"
        base = getattr(message, "text", None) or ""
        try:
            await query.edit_message_text(
                truncate(f"{base}\n\n=> {outcome_text(outcome)}"), reply_markup=None
            )
        except Exception:
            log.exception("could not edit proposal message %s", proposal_id)

    async def _on_error(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        err = context.error
        log.error("telegram handler error: %s", type(err).__name__ if err else "unknown")
