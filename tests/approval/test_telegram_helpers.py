from pm_agent.approval.telegram_bot import (
    callback_data, is_owner_chat, outcome_text, parse_callback, truncate,
)


def test_callback_roundtrip():
    assert callback_data("abc123", True) == "ap:abc123"
    assert callback_data("abc123", False) == "rj:abc123"
    assert parse_callback("ap:abc123") == ("abc123", True)
    assert parse_callback("rj:abc123") == ("abc123", False)
    assert len(callback_data("f" * 32, True).encode()) <= 64


def test_parse_callback_rejects_garbage():
    for bad in (None, "", "ap:", "xx:abc", "ap:abc:def", "ap:a b", "AP:abc", "ap:" + "a" * 80):
        assert parse_callback(bad) is None


def test_is_owner_chat():
    assert is_owner_chat(42, 42)
    assert not is_owner_chat(43, 42)
    assert not is_owner_chat(None, 42)


def test_truncate():
    assert truncate("abc") == "abc"
    t = truncate("x" * 5000)
    assert len(t) == 4096 and t.endswith("…")


def test_outcome_text():
    assert "APPROVED" in outcome_text("approved")
    assert "requote" in outcome_text("requoted").lower()


def test_notifier_builds_without_network():
    from pydantic import SecretStr
    from telegram.ext import CallbackQueryHandler, CommandHandler

    from pm_agent.approval.telegram_bot import TelegramNotifier

    async def status() -> str:
        return "ok"

    async def pf():
        raise AssertionError("not called")

    n = TelegramNotifier(SecretStr("123:ABC"), 42, {"status": status}, pf)
    handlers = [h for group in n._app.handlers.values() for h in group]
    cmds = [h for h in handlers if isinstance(h, CommandHandler)]
    assert [sorted(h.commands) for h in cmds] == [["status"]]
    assert 42 in cmds[0].filters.chat_ids
    cbs = [h for h in handlers if isinstance(h, CallbackQueryHandler)]
    assert len(cbs) == 1 and cbs[0].block is False


def test_notifier_rejects_unknown_command():
    import pytest
    from pydantic import SecretStr

    from pm_agent.approval.telegram_bot import TelegramNotifier

    async def x() -> str:
        return ""

    with pytest.raises(ValueError):
        TelegramNotifier(SecretStr("123:ABC"), 42, {"buy": x}, x)  # type: ignore[arg-type]


# --- handler-level tests with fake Update objects (no network) ---------------------

from types import SimpleNamespace  # noqa: E402

from pydantic import SecretStr  # noqa: E402

from pm_agent.approval.telegram_bot import TelegramNotifier  # noqa: E402

OWNER = 42


class FakeQuery:
    def __init__(self, data, chat_id, user_id, text="proposal text"):
        self.data = data
        self.message = SimpleNamespace(chat=SimpleNamespace(id=chat_id), text=text)
        self.from_user = SimpleNamespace(id=user_id)
        self.answers: list = []
        self.edits: list = []

    async def answer(self, text=None):
        self.answers.append(text)

    async def edit_message_text(self, text, reply_markup=None):
        self.edits.append((text, reply_markup))


class FakeApprovals:
    def __init__(self, outcome="approved"):
        self.calls: list = []
        self.outcome = outcome

    async def on_decision(self, pid, approve, chat_id):
        self.calls.append((pid, approve, chat_id))
        return self.outcome


def notifier(commands=None):
    async def pf():
        raise AssertionError("not called")
    n = TelegramNotifier(SecretStr("123:ABC"), OWNER, commands or {}, pf)
    ap = FakeApprovals()
    n.attach(ap)  # type: ignore[arg-type]
    return n, ap


async def test_owner_callback_decides_and_edits():
    n, ap = notifier()
    q = FakeQuery("ap:abc123", OWNER, OWNER)
    await n._on_callback(SimpleNamespace(callback_query=q), None)
    assert ap.calls == [("abc123", True, OWNER)]
    assert len(q.answers) == 1
    text, markup = q.edits[0]
    assert text.startswith("proposal text") and "APPROVED" in text and markup is None


async def test_foreign_chat_callback_ignored():
    n, ap = notifier()
    q = FakeQuery("ap:abc123", 999, 999)
    await n._on_callback(SimpleNamespace(callback_query=q), None)
    assert ap.calls == [] and q.answers == [] and q.edits == []


async def test_foreign_user_in_owner_chat_ignored():
    n, ap = notifier()
    q = FakeQuery("ap:abc123", OWNER, 999)
    await n._on_callback(SimpleNamespace(callback_query=q), None)
    assert ap.calls == [] and q.answers == [] and q.edits == []


class FakeMsg:
    def __init__(self, text):
        self.text = text
        self.replies: list = []

    async def reply_text(self, text):
        self.replies.append(text)


async def test_foreign_chat_command_ignored_and_owner_served():
    called: list = []

    async def status() -> str:
        called.append(1)
        return "all good"

    n, _ = notifier({"status": status})
    msg = FakeMsg("/status")
    await n._command(SimpleNamespace(effective_chat=SimpleNamespace(id=999),
                                     effective_message=msg), None)
    assert called == [] and msg.replies == []
    # The PTB-level filter rejects it too.
    from telegram.ext import CommandHandler
    h = next(h for g in n._app.handlers.values() for h in g if isinstance(h, CommandHandler))
    assert 999 not in h.filters.chat_ids
    await n._command(SimpleNamespace(effective_chat=SimpleNamespace(id=OWNER),
                                     effective_message=msg), None)
    assert called == [1] and msg.replies == ["all good"]
