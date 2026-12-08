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

    n = TelegramNotifier(SecretStr("123:ABC"), 42, {"status": status}, pf, 30)
    handlers = [h for group in n._app.handlers.values() for h in group]
    cmds = [h for h in handlers if isinstance(h, CommandHandler)]
    assert [sorted(h.commands) for h in cmds] == [["status"]]
    assert 42 in cmds[0].filters.chat_ids
    assert any(isinstance(h, CallbackQueryHandler) for h in handlers)


def test_notifier_rejects_unknown_command():
    import pytest
    from pydantic import SecretStr

    from pm_agent.approval.telegram_bot import TelegramNotifier

    async def x() -> str:
        return ""

    with pytest.raises(ValueError):
        TelegramNotifier(SecretStr("123:ABC"), 42, {"buy": x}, x, 30)  # type: ignore[arg-type]
