"""Typed, frozen configuration. Limits and mandate are loaded once from YAML."""

from datetime import time
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_STRICT = ConfigDict(extra="forbid", frozen=True)


class Limits(BaseModel):
    model_config = _STRICT

    risk_per_trade_pct: float = 1.0
    max_position_pct: float = 20.0
    max_open_positions: int = 5
    max_futures_contracts: int = 1
    futures_enabled: bool = False
    futures_min_nav_usd: float = 15000
    allow_credit_spreads: bool = False
    daily_loss_halt_pct: float = 3.0
    drawdown_halt_pct: float = 10.0
    min_stock_adv: int = 1_000_000
    max_option_spread_pct: float = 10.0
    min_open_interest: int = 500
    max_quote_age_s: int = 60
    regime_budget_pct: dict[str, float] = Field(
        default_factory=lambda: {"risk_on": 100, "neutral": 60, "risk_off": 30}
    )
    max_proposals_per_cycle: int = 3
    price_tolerance_stock_pct: float = 0.5
    # A stock may be bought above the memo's entry (a daily-bar level, last night's
    # close) by up to this fraction of its ATR, re-anchored to the market, provided the
    # trade still pays at least min_reward_risk to 1 from there.
    max_chase_atr_frac: float = 0.5
    min_reward_risk: float = 2.0
    price_tolerance_option_pct: float = 5.0
    # Paper mode only: when no idea passes on a day, send the owner the best one that had
    # a risk review, at half size. Every hard limit still applies.
    fallback_idea: bool = False
    fallback_hold_days: int = 5  # NYSE sessions before a close is proposed


class Mandate(BaseModel):
    model_config = _STRICT

    mode: Literal["dry_run", "paper", "live"] = "paper"
    # "delayed": free 15-min delayed quotes (no market-data subscription). IB's paper
    # account still simulates fills, against delayed prices. dry_run is always delayed.
    market_data: Literal["live", "delayed"] = "live"
    live_trading: bool = False
    allow_us_etfs: bool = False
    long_only_stocks: bool = True
    ib_host: str = "127.0.0.1"
    ib_port: int = 4002
    ib_client_id: int = 17
    approval_expiry_min: int = 30
    expiry_propose_days: int = 5
    expiry_force_days: int = 1
    llm_daily_token_budget: int = 2_000_000

    @model_validator(mode="after")
    def _live_needs_live_data(self) -> "Mandate":
        if self.mode == "live" and self.market_data == "delayed":
            raise ValueError("mode live requires market_data: live (delayed quotes are "
                             "for dry_run and paper only)")
        return self


class Schedule(BaseModel):
    model_config = _STRICT

    morning: time = time(8, 30)
    proposals: time = time(9, 45)
    reviews: list[time] = Field(default_factory=lambda: [time(12, 30), time(15, 0)])
    eod_cancel: time = time(15, 55)
    journal: time = time(16, 30)


class Secrets(BaseSettings):
    """From the environment / .env only. Not needed to load Settings."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    telegram_bot_token: SecretStr
    telegram_chat_id: int


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mandate: Mandate
    limits: Limits
    schedule: Schedule
    watchlist: list[str]


def _read(path: Path) -> dict:
    return yaml.safe_load(path.read_text()) or {}


def load_settings(config_dir: Path) -> Settings:
    config_dir = Path(config_dir)
    return Settings(
        mandate=Mandate(**_read(config_dir / "mandate.yaml")),
        limits=Limits(**_read(config_dir / "limits.yaml")),
        schedule=Schedule(**_read(config_dir / "schedule.yaml")),
        watchlist=list(_read(config_dir / "watchlist.yaml").get("symbols") or []),
    )
