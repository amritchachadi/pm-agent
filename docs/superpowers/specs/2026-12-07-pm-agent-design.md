# PM Agent — design

Date: 2026-12-07 (rev. 2026-12-08) · Status: draft for approval

## 1. Intent

An AI agent that runs a small real-money IBKR account the way the PM of a large hedge
fund runs a book: a daily read of the market, a thesis for every position, sizing from
risk, an independent risk check, and a journal that feeds back into tomorrow. It
**proposes**; the owner **approves every order** from their phone. It never sends an
order on its own.

Capital: start with USD 5k, grow toward ~25k. Real money, so safety and auditability
outrank cleverness.

## 2. Goals, non-goals, anti-goals

**Goals**
- Daily PM cycle (§5) that produces a small number of well-argued trade proposals.
- Every proposal sized by code from a stated stop / max loss, checked against hard limits.
- Owner approves or rejects each proposal on Telegram; approved orders are placed on IBKR
  with a protective stop where applicable.
- Full audit trail: every memo, risk verdict, approval, order, fill and daily P&L in SQLite.
- Runs unattended on the owner's Mac during US market days; survives IB Gateway restarts.

**Non-goals (v1)**
- Intraday or high-frequency trading. Holding period is days to weeks.
- Backtesting the AI's judgement (LLM look-ahead makes it unreliable).
- Multiple accounts, non-US markets, crypto.
- A web dashboard (Telegram + SQLite + logs are enough for v1).

**Anti-goals (failure even if it "works")**
- Any order reaching IBKR without an explicit owner approval of that specific proposal.
- The LLM being able to change, waive or argue past a hard limit.
- Selling options without a hedge (undefined loss), in any form.
- Silent failure: a crash, disconnect or rejected order the owner doesn't hear about.
- Acting on stale prices or on a portfolio view that disagrees with IBKR.

## 3. Constraints

- Broker: Interactive Brokers via **IB Gateway** (TWS API). IBKR Desktop does not serve the
  API. Paper account first (gateway port 4002), live later (port 4001).
- Instruments: US stocks/ETFs, US equity/index options, CME micro futures (MES, MNQ, etc.)
  and options on them. Small account ⇒ micro contracts only.
- Day trading: FINRA removed the PDT $25k minimum effective 2026-06-04 (phase-in to
  2027-10-20). IBKR's own implementation must be checked on the account before any
  same-day round trip; v1 is swing-only so this rarely matters.
- Owner supplies secrets in `.env` themselves (Anthropic API key, Telegram bot token,
  IBKR login for IBC). Claude never handles them.
- Switching from paper to live is a config change the **owner** makes; the build ships
  with live disabled.
- Account (read via the IBKR connector, 2026-12-07): base currency **EUR**, ~€5, no
  positions, buying power = cash (looks like a cash account). If the owner is an EU retail
  client, US-domiciled ETFs are generally not purchasable (PRIIPs/KID). The owner converts
  EUR→USD; the agent never trades FX.
- The strategy settings and limits are the owner's decisions. Defaults below are starting
  values, not investment advice.

## 4. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | NautilusTrader engine + AI PM beside it | Institutional engine, built-in risk engine and backtester; but event-driven/tick-oriented, awkward fit for a daily cycle with 30-minute approval waits, heaviest to learn and debug; uses its own IB adapter, not ib_async. |
| **B** | **Lean service on ib_async (chosen)** | Small, readable code; fits a few orders a day; stocks/options/futures/brackets are straightforward in ib_async. We write and test our own risk module and have no ready backtester. |
| C | Lumibot | Dropped: weakest on options and futures, half the mandate. |

**Chosen: B**, by the owner. Nautilus may be added later purely as a research/backtest
tool for the systematic screens.

## 5. The PM process (agreed)

Times are US/Eastern, NYSE trading days only.

1. **08:30 Morning meeting — regime.** Inputs: VIX, 2y and 10y Treasury yields, dollar
   index, S&P 500 trend (price vs 50/200-day averages) and breadth, today's economic
   releases, earnings dates for watchlist and holdings. Output: regime label
   `risk_on | neutral | risk_off` and a **gross exposure budget** for the day
   (default 100% / 60% / 30% of NAV; configurable).
2. **Idea sourcing**, three feeds:
   - (a) **Catalysts** — owner-maintained watchlist; upcoming earnings/events.
   - (b) **Systematic screens** — on a liquid universe (default: S&P 100 constituents;
     US ETFs excluded unless `allow_us_etfs: true`): trend/momentum, and
     pullback-within-trend. Long signals only. Deterministic code.
   - (c) **Index views** — expressed via micro futures or index option spreads.
3. **Thesis memo per idea** (LLM, structured output): thesis; what's priced in;
   catalyst and horizon; **expression** (stock vs debit spread vs long option vs micro
   future, chosen for payoff per unit of risk); entry (limit price); invalidation level /
   max loss; target; confidence. The LLM does **not** choose quantity.
4. **Sizing (code).** Quantity from risk budget: stock/future qty =
   floor(risk_per_trade × NAV / (|entry − stop| × multiplier)); options/spreads qty =
   floor(risk_per_trade × NAV / max_loss_per_contract). Zero ⇒ idea dropped with reason.
5. **Risk officer (separate LLM pass)** argues against each memo (crowding, event risk,
   correlation with book, liquidity/spreads, thesis holes) and returns
   `pass | revise | reject` with reasons. Then the **hard-limit check (code)** runs.
   Only ideas that pass both are proposed. Max proposals per cycle: 3 (configurable).
6. **09:45 proposals to owner** on Telegram (§7) — after the open so quotes are live.
   The 08:30 work prepares; nothing is proposed pre-market.
7. **12:30 and 15:00 reviews.** For each open position: price vs stop/target, thesis
   still valid given news/regime. May propose **trim / exit / adjust stop** — these also
   need approval.
8. **16:30 end-of-day journal.** NAV snapshot, P&L by position and by idea source,
   hits/misses, a short LLM-written lessons note. Yesterday's journal and the open
   theses are inputs to the next morning meeting.

## 6. Hard limits (code-enforced, owner-configurable)

Checked when a proposal is created **and again** at approval time against the live
portfolio. Any breach ⇒ proposal blocked with the reason shown. The LLM never sees a
way to change these; they live in `config/limits.yaml`, read-only to the agent.

| Limit | Default |
|---|---|
| Risk per trade (loss at stop / max loss) | 1.0% of NAV |
| Max single position (notional, or max loss for options) | 20% of NAV |
| Max open positions | 5 |
| Max micro-futures contracts (total) | 1, and futures **disabled** (`futures_enabled: false`) until NAV ≥ USD 15k |
| Exposure measure | stocks: market value; options and futures: loss at stop / max loss (gross budget and 20% cap use this) |
| Gross exposure | ≤ regime budget (§5.1) |
| Stocks | **long only**; bearish views via put debit spreads |
| Options | long options or debit spreads only; credit spreads only if fully defined-risk and owner enables; **never** uncovered short options |
| Daily loss | at −3% of start-of-day NAV: no new entry proposals until next day |
| Drawdown | at −10% from high-water mark: halt all new entries until owner sends `/resume` |
| Liquidity | stock ADV ≥ 1M shares; option bid/ask spread ≤ 10% of mid; open interest ≥ 500 |
| Price staleness | quote older than 60s ⇒ block |
| Account mode | if `live_trading: false`, refuse to connect to any non-paper account (paper IDs start `DU`) |

## 7. Approval flow (agreed)

- Telegram bot, accepts commands only from the owner's configured chat ID.
- Proposal message: instrument, side, quantity, limit price, stop, max loss ($ and % NAV),
  % of NAV used, regime, 3–5 line thesis, risk-officer verdict. Buttons: **Approve /
  Reject**.
- **Expiry:** 30 minutes (configurable). Expired ⇒ nothing happens; logged.
- **On approve:** re-fetch quote, re-run hard limits. If price has moved beyond
  tolerance (default 0.5% stocks/futures, 5% options premium) from the proposed limit,
  the agent re-asks with the new numbers instead of trading.
- **Orders:** limit entry. Stocks and micro futures get an attached **GTC stop** (bracket,
  so the stop is live at IBKR even if the agent is down). Long options and debit spreads
  need no stop (max loss is the premium); an optional mental stop is handled by the
  reviews. Spreads go as IBKR combo (BAG) orders.
- Unfilled entry by end of day ⇒ cancelled and reported (no carry-over).
- **Option expiry:** 5 trading days before expiry the agent proposes closing. If not
  approved by 1 trading day before expiry, it **closes automatically** and reports it.
  This and protective stops are the only orders placed without a per-order approval.
- **Ownership:** every position in the account counts toward limits, including ones the
  owner opens by hand; those are reported but not reviewed or exited by the agent.
- Owner commands: `/status`, `/positions`, `/halt` (stop proposing, cancel working
  entries; protective stops stay), `/resume`, `/journal`.
- Every fill, rejection, cancel, disconnect and error is pushed to Telegram.

## 8. Architecture

One long-running Python process (asyncio), project at `~/FinDev/pm-agent`.

```
config/        mandate.yaml, limits.yaml, watchlist.yaml, schedule.yaml
src/pm_agent/
  broker/      ib_async wrapper: connect/reconnect, account & positions, quotes,
               historical bars, contract qualification (STK/OPT/FUT/FOP/BAG),
               order placement (bracket, combo), order/fill events
  data/        market backdrop, universe, calendars (economic, earnings)
  screens/     deterministic momentum and pullback screens
  brain/       Claude calls: regime, thesis memo, risk officer, review, journal;
               prompts + JSON schemas for structured output
  risk/        sizing + hard-limit checks (pure functions, no I/O)
  approval/    Telegram bot, proposal lifecycle (pending/approved/rejected/expired)
  execution/   turn an approved proposal into IBKR orders; reconcile
  store/       SQLite: proposals, verdicts, decisions, orders, fills, nav, journal
  scheduler/   trading-day calendar + the §5 timetable
  app.py       wiring, startup reconciliation, graceful shutdown
tests/         unit tests (risk, sizing, lifecycle) + paper-account integration tests
```

**Key choices**
- Python 3.12+, `uv`, `ib_async`, `anthropic`, `python-telegram-bot`, `exchange_calendars`,
  `pandas`, `pydantic` (config + LLM output schemas), SQLite via `sqlite3`/`sqlmodel`.
- LLM: Claude via Anthropic API, `claude-opus-5-5` for every call; cost is tuned with
  `output_config.effort` (`high` for thesis memos and risk officer, `low` for regime,
  reviews, journal). Switching routine calls to a cheaper model is the owner's call.
  Structured output via `messages.parse` + pydantic; server-side refusal fallback on;
  invalid output or a final refusal ⇒ idea dropped, logged.
- **Data source for v1: IBKR only** (quotes, bars, indices such as VIX/TNX, IBKR news
  headlines where subscribed). Economic and earnings calendars: builder picks a free
  source (see §11).
- **Startup reconciliation:** on start and after every reconnect, positions and open
  orders are read from IBKR and are the source of truth; local state is corrected and
  differences reported.
- **Modes:** `dry_run` (everything except order placement; proposals still go to
  Telegram, approvals logged; staleness check relaxed so delayed data works),
  `paper`, `live`. dry_run tests proposal quality only (no simulated portfolio); the
  paper account is the full end-to-end test. Ships in `paper` mode.
- Market breadth is computed over the S&P 100 universe; dollar index used if IBKR
  provides it, otherwise omitted from the regime memo.

## 9. Operations

- IB Gateway managed by **IBC** for unattended login and the daily restart; the agent
  reconnects automatically and alerts if down > 5 minutes during market hours.
- Process kept alive by `launchd`; Mac must not sleep during market hours (`caffeinate`
  or Energy settings).
- Logs to file (rotating) + SQLite audit; a daily heartbeat message on Telegram.
- LLM cost cap: daily token budget in config; when reached, no new memos that day.

## 10. Rollout

1. **Paper trading first (owner's choice, 2026-12-08).** Owner resets the IBKR paper
   account to ~USD 5k so sizing is realistic. Optional short dry run before it to check
   proposal quality. At least 4 weeks of approvals and fills on paper.
2. **Before live, owner decides for real:** margin vs cash account and options level,
   long-only, futures threshold, auto-close at expiry. The paper defaults above stand in
   until then.
3. **Live** — owner sets `live_trading: true`, points at port 4001, funds $5k.
   Limits stay at defaults until owner changes them.

## 11. Left to the builder

- Exact free sources for economic and earnings calendars (must be no-key or owner-supplied
  key; fail soft: missing calendar ⇒ noted in memo, not a crash).
- Prompt wording, within the §5 structure.
- Option contract selection rules (expiry window, strike/delta choice for debit spreads)
  — propose defaults in the plan for owner review.
- Market-data subscriptions needed on the IBKR account — list them in the README.
