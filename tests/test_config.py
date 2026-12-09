from datetime import time
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from pm_agent.config import Mandate, Secrets, load_settings

CONFIG = Path(__file__).resolve().parent.parent / "config"


def test_defaults_match_spec():
    s = load_settings(CONFIG)
    assert s.limits.risk_per_trade_pct == 1.0
    assert s.limits.futures_enabled is False
    assert s.mandate.mode == "paper" and s.mandate.live_trading is False
    assert s.mandate.ib_port == 4002
    assert s.limits.regime_budget_pct == {"risk_on": 100, "neutral": 60, "risk_off": 30}
    assert s.schedule.morning == time(8, 30)
    assert s.schedule.reviews == [time(12, 30), time(15, 0)]
    assert s.watchlist == []


def test_limits_are_frozen():
    with pytest.raises(ValidationError):
        load_settings(CONFIG).limits.risk_per_trade_pct = 5


def test_unknown_key_rejected(tmp_path):
    for f in CONFIG.glob("*.yaml"):
        (tmp_path / f.name).write_text(f.read_text())
    (tmp_path / "limits.yaml").write_text(yaml.safe_dump({"risk_per_trade": 2}))
    with pytest.raises(ValidationError):
        load_settings(tmp_path)


def test_load_settings_ignores_env_secrets(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert load_settings(CONFIG).mandate.mode == "paper"


def test_secrets_read_env_and_hide_token(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "abc123")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    s = Secrets(_env_file=None)
    assert s.telegram_chat_id == 42
    assert s.telegram_bot_token.get_secret_value() == "abc123"
    assert "abc123" not in repr(s)


def test_market_data_defaults_to_live():
    assert Mandate().market_data == "live"


def test_delayed_market_data_allowed_in_paper_and_dry_run():
    assert Mandate(mode="paper", market_data="delayed").market_data == "delayed"
    assert Mandate(mode="dry_run", market_data="delayed").market_data == "delayed"


def test_live_mode_refuses_delayed_market_data():
    with pytest.raises(ValidationError, match="delayed"):
        Mandate(mode="live", live_trading=True, market_data="delayed")
