# pm-agent

An AI portfolio manager for one Interactive Brokers (IBKR) account. Claude
(`claude-opus-5-5`) plays the role of a hedge-fund PM. It reads the market each morning,
looks for ideas, writes a short thesis for each one, has a second "risk officer" pass argue
against it, and sizes each trade with fixed rules. Then it sends you the trade on Telegram.

**Nothing is traded until you tap Approve.** Every entry, exit and expiry close is a
proposal you approve or reject on Telegram.

There is one exception. An agent option position still open **1 trading day before
expiry** (`expiry_force_days` in `config/mandate.yaml`) is closed automatically, even if
you rejected the close. The close is logged and sent to you as an `AUTO-CLOSE` message.
Protective stops, which sit at IBKR from the moment you approve an entry, are the only
other orders that run without a new tap.

**Paper first.** The agent ships in paper mode and refuses any account whose id does not
start with `DU` (an IBKR paper account). Claude never switches it to live. Going live is
your change only, and it takes three things:

- in `config/mandate.yaml`: `mode: live`, `live_trading: true` and `ib_port: 4001`;
- IB Gateway logged in to your **live** account (IBC `TradingMode=live`, port 4001);
- a restart of the agent.

Claude is not a licensed financial advisor. The strategy, the limits and the decision to
trade real money are yours.

---

## 1. Setup checklist

Do these once, in order. Tick each box.

### IBKR and IB Gateway

- [ ] Install **IB Gateway (stable)** from IBKR's website.
- [ ] Install **IBC** (github.com/IbcAlpha/IBC). It logs IB Gateway in without you and
      handles its daily restart. Use `ops/ibc/config.ini.example` as a guide for your
      IBC `config.ini`; IBC's own sample `config.ini` is the authority.
- [ ] In IB Gateway, open Configure > Settings > API > Settings and set:
  - [ ] socket port **4002** (paper);
  - [ ] **"Read-Only API" off** (the agent must be able to send orders);
  - [ ] trusted IP **127.0.0.1**.
- [ ] In Client Portal, **reset the paper account to about 5,000 USD**, so position sizes
      are realistic.
- [ ] In Client Portal, turn on **market-data sharing with the paper account**.
- [ ] Check your **market-data subscriptions**:
  - [ ] US Securities Snapshot & Futures Value Bundle
  - [ ] US Equity and Options Add-On
  - [ ] OPRA (US options)
  - No subscriptions yet? Set `market_data: delayed` in `config/mandate.yaml` (paper or
    dry_run only; live refuses it). The agent then uses IBKR's free 15-minute delayed
    quotes and the paper account still simulates orders and fills, against those delayed
    prices: the whole workflow runs, but fill prices and slippage are not realistic.

### Telegram

- [ ] In Telegram, talk to **@BotFather**, send `/newbot` and follow the steps. Keep the
      **bot token** it gives you. It is a password: never share it.
- [ ] Get your **chat id**:
  1. Open a private chat with your new bot and send it any message (for example "hi").
  2. In a browser, open `https://api.telegram.org/bot<TOKEN>/getUpdates`, with your
     token in place of `<TOKEN>`. Do this before the agent is running.
  3. Find `"chat":{"id":` followed by a number. That number is your chat id.
  4. Close the page. Its address contains your token.

  Use a private chat with the bot, not a group. The bot only answers taps and commands
  from this one chat.

### The project

- [ ] Install `uv` (docs.astral.sh/uv) if you don't have it.
- [ ] In the project folder, run `uv sync`.
- [ ] Copy the secrets template: `cp .env.example .env`. Then fill in `.env`:
  - `TELEGRAM_BOT_TOKEN=` your bot token
  - `TELEGRAM_CHAT_ID=` your chat id (a number)

  `.env` is git-ignored. Never commit it.
- [ ] Sign in to Anthropic so the agent can call Claude:
  - **Preferred:** run `ant auth login`.
  - **Alternative:** an `ANTHROPIC_API_KEY`. The agent does **not** read this key from
    `.env`. Set it in the environment that runs the agent: your shell for a manual run,
    or `EnvironmentVariables` in your copy of the launchd plist (see section 7). Then
    `chmod 600` that copy.
  - **Warning:** if Claude Code's own `/login` is about to expire, run `/login` in
    Claude Code **first**. Otherwise Claude Code may switch to this Console sign-in, and
    your Claude Code use would then be billed to the Console organization.

### Files you must check yourself

- [ ] `config/sp100.txt`: the S&P 100 list the screens use. It was written from memory,
      not from an index feed. Compare it with the official list and refresh it from time
      to time.
- [ ] `config/us_etfs.txt`: US ETFs the agent must not trade unless you set
      `allow_us_etfs: true`. Check that it lists the ETFs you care about.
- [ ] `config/econ_calendar.yaml`: dates of CPI, jobs reports (NFP) and Fed (FOMC)
      decisions. FOMC dates were typed from memory; CPI and NFP dates are estimates.
      **Check them against BLS.gov and the Fed's calendar, and add new dates by hand.**
      Nothing updates this file for you.
- [ ] `config/watchlist.yaml`: optional names you want the agent to look at
      (`symbols: [AAPL, MSFT]`). It starts empty.

### Keep the Mac awake

- [ ] The Mac must not sleep during US market hours (and from 08:30 ET). Keep it plugged
      in and, in System Settings > Battery/Energy, stop automatic sleep. Or run
      `caffeinate -s` in a Terminal window during the day.

### Start it

- [ ] Run the paper smoke test first: section 6, item 1.
- [ ] Edit and install the launchd file, then start the agent:
      `launchctl load ~/Library/LaunchAgents/com.pm-agent.plist` (section 7).
- [ ] Within a minute, Telegram should say `pm-agent started: mode paper, account DU...`.

---

## 2. Daily schedule (US Eastern time, NYSE trading days only)

| Time | Job | What it does |
|---|---|---|
| 08:30 | morning | Saves NAV. Reads the market (VIX, yields, S&P 500 trend and breadth, today's economic dates, earnings dates). Claude picks the regime: `risk_on`, `neutral` or `risk_off`. That sets today's exposure budget (100% / 60% / 30% of NAV). Prepares candidate ideas. Checks the drawdown halt. Sends the daily **Heartbeat** message. |
| 09:45 | proposals | Sizes each idea, runs the risk officer and the hard limits, and sends you at most 3 proposals. Skipped if trading is halted. Then the **expiry sweep** runs: agent options within 5 trading days of expiry get a close proposal; within 1 trading day they are closed automatically. The sweep also runs at every review and after every start-up or reconnect during market hours, so it never depends on this job. |
| 12:30 and 15:00 | review | Reviews the agent's own positions. May propose a full **exit** or a **trim** (half the holding; needs your approval). Stop changes come only as advisory notes (section 5). Runs even if the drawdown check fails (you get a message). Then the expiry sweep. |
| 15:55 | eod_cancel | Cancels entries that have not filled (no carry-over to tomorrow). A part-filled entry keeps a stop for the shares it bought. Then checks every agent stop against what the agent holds and fixes stops that cover too little or too much. |
| 16:30 | journal | NAV, P&L by position and by idea source, and a short lessons note. `/journal` shows it. |

- Proposals expire after **30 minutes** (`approval_expiry_min`). Expired means nothing
  happens.
- On early-close days, eod_cancel runs 10 minutes before the close, and reviews after the
  close are dropped.
- If the agent starts mid-day, earlier jobs are not run. After an IB outage, a proposals
  job more than 30 minutes late is skipped. The expiry sweep still runs in both cases.

---

## 3. Telegram commands

Only your chat id is obeyed.

| Command | What it does |
|---|---|
| `/halt` | No new entries. Cancels entries that have not filled yet. **Stops and exits stay.** |
| `/resume` | Lifts the halt. **It also resets the drawdown high-water mark to today's NAV**: the 10% drawdown limit then counts from here, not from the old peak. |
| `/status` | Mode, account, NAV, halt state, open proposals, IB connection. |
| `/positions` | Every position, split into agent and manual shares. |
| `/journal` | The latest end-of-day journal. |

When you tap Approve, the agent re-checks the price and every limit first. If the price
moved too far, you get a new proposal with new numbers instead of a trade.

---

## 4. Hard limits (`config/limits.yaml`)

The code enforces these when a proposal is made **and again** when you approve it. Claude
cannot change them. Defaults:

- risk per trade 1% of NAV; largest position 20% of NAV; at most 5 open positions;
- stocks long only; options only as long options or debit spreads; no credit spreads;
- futures **off** (`futures_enabled: false`) until NAV is at least 15,000 USD; then at
  most 1 micro contract;
- daily loss 3%: no new entries until tomorrow;
- drawdown 10% from the high-water mark: halt until you send `/resume`;
- liquidity: stock daily volume at least 1M shares; option spread at most 10%; option
  open interest at least 500; quotes older than 60 s are refused;
- at most 3 proposals per cycle; Claude's daily token budget is in `config/mandate.yaml`.

---

## 5. Safety behaviour you must know

- **One agent lot per instrument.** v1 never adds to a position. A second entry on a
  symbol the agent already holds (or is buying) is refused.
- **Your manual positions** count toward every limit (position count, exposure, budget).
  The agent never reviews, sells or puts stops on them.
- **Wrong account or wrong mode.** If IB Gateway is logged in to the wrong account (for
  example a live account in paper mode), you get `STOPPED: AccountSafetyError ...`
  (or `BrokerModeError`). The agent stays running with **all jobs stopped**, and
  `/status` shows `IB: STOPPED`. Fix the login or the config, then **restart it by hand**:
  `launchctl unload` then `launchctl load` (section 7). It never retries by itself.
- **Fills missed during a long outage.** After a reconnect the agent catches up on fills
  from IBKR, but IBKR only reports **today's** executions. After an outage longer than a
  day, watch for the position-mismatch message (`Reconcile: the agent's fills say ... but
  IB confirms ...`) and check those positions in TWS.
- **Do not sell the agent's shares by hand.** The agent tracks its shares from its own
  fills. If you sell them yourself:
  - its records still show the shares, so **new entries on that symbol are refused**;
  - you get `UNPROTECTED/OVER-COVERED <symbol> — check manually: IB confirms no agent
    holding`;
  - **the agent's stop (order ref `pm-...:stop`) stays live at IBKR. Cancel it by hand in
    TWS**, or it could later sell shares you no longer hold.

  The clean way out is the agent's own exit: approve its exit proposal at a review, or
  let its stop fill. Those fills update its records. `/positions` shows the agent and
  manual split. **If you already sold by hand, v1 has no clean fix:** there is no command
  to clear the records, and that symbol stays blocked for new agent entries. See Known
  limitations.
- **Trims** sell half of the agent's holding (at least 1 share) and need your approval.
  After a trim fill the agent re-checks the stop and raises or re-places it if it no
  longer covers what is left. The paper check in section 6 (item 5) has not been done
  yet. A **stop change**
  (`adjust_stop`) arrives as an advisory note only. Move the stop yourself in TWS if
  you agree.
- **Stock entries far from the market are dropped.** If Claude's entry price is more
  than 0.5% from the live mid (`price_tolerance_stock_pct`), the idea is dropped. This
  also drops "buy on a pullback below the market" ideas. **Review this tolerance before
  going live.**
- **Stops live at IBKR.** Stock and futures entries go in with a GTC stop attached, so
  the stop works even if the agent or the Mac is down. A stock or futures entry whose
  stop is not below its limit price (for example after a re-quote moved the price
  through the stop) is blocked when you approve it.
- **One exit at a time per position.** While an agent exit, trim or expiry close is
  working at IBKR (or another one was approved first), a second one is refused with
  `FAILED ... exit already in flight`. Wait for the first to fill or expire.
- **IBKR rejections and outside cancels are reported.** If IBKR rejects an agent order,
  or it is cancelled outside the agent (by you in TWS, or a DAY exit expiring), you get
  `REJECTED by IB: ...` or `CANCELLED at IB: ...` with IBKR's reason and how much filled.
  A rejected exit means the position is **still held** with its stop live. At 15:55,
  an entry the agent still thought was working but IBKR no longer lists is reported as
  `EOD: entry ... has no live order at IB`.
- **Options too close to expiry are refused.** Claude picks the option contract. An
  option or spread entry expiring within 5 trading days (`expiry_propose_days`) is
  dropped before you see it, and blocked if you approve one.

---

## 6. Paper verification checklist

Some behaviour can only be proven on a real paper account. Please run these and tell the
developer what you saw.

1. **Smoke test.** Stop the agent first (`launchctl unload ...`): two programs on one
   bot get in each other's way. Then run `uv run python scripts/smoke_paper.py`.
   - What it does: prints the account id, NAV and an AAPL quote. Then it sends you a TEST
     proposal (id starting `SMOKE-`) to BUY 1 AAPL at half the price, so it cannot fill.
     Tap **Approve**. It places the order, checks IBKR shows it working, cancels it,
     checks it is gone, and checks that it never filled.
   - **The agent must stay stopped while the smoke test runs.** Start it again
     afterwards.
   - Look for: the account starts with `DU`, `LLM CHECK OK` near the top (one tiny
     Claude API call through the agent's own client), and the last line is **`SMOKE
     OK`**.
   - If it prints `LLM CHECK FAILED`, IBKR and Telegram were still tested, but the agent
     cannot reach Claude (API key or login, network): the run ends `SMOKE NOT OK` and
     exits with code 4. Fix the Claude access and run it again.
   - If it prints `WARNING ... Cancel ... by hand`, cancel the `pm-SMOKE-...` order in
     TWS, and check for an AAPL position.
   - If it prints `FILLED n AAPL: sell by hand`, the test order was executed. Sell those
     AAPL shares by hand in TWS. It never prints SMOKE OK in that case.
   - Why the order reference starts with `pm-SMOKE-`: the agent only cancels orders
     whose reference starts with `pm-`. Without that prefix the script could not cancel
     its own order. `SMOKE` marks it as a test, not an agent trade.
   - If the agent later sends `Unknown agent order pm-SMOKE-...`, a smoke order was left
     behind. Cancel it by hand in TWS.
   - The test is never saved in the agent's database.
2. **First real Claude call.** Watch the first 08:30 run.
   - Look for: the Heartbeat arrives and there is **no** `Regime LLM unavailable this
     morning` message on Telegram. In `logs/pm-agent.log` there are **no `llm:` warnings**
     (for example `authentication failed`, a refusal, or an error about fallbacks, effort
     or structured output). The regime is saved in `data/pm-agent.sqlite` (event
     `regime`).
3. **Bracket stop on a partial fill.** When an entry fills only partly, look at its stop
   in TWS.
   - Look for: the stop child protects (sells) only the shares actually filled, not the
     full order.
4. **Raising a stop's size.** When the agent resizes a live GTC stop
   (`modify_stop_qty`), including the stop child of a still-working bracket.
   - Look for: TWS shows the new quantity, and the bracket child still follows the
     parent's fills.
5. **OCA exit.** When you approve an exit, the agent sends a new stop and a DAY exit in
   one OCA group (type 2).
   - Look for: when the exit fills, the stop shrinks by exactly the filled quantity (or
     is cancelled if fully filled). Nothing is sold twice. After the first approved trim,
     also check that the stop covers exactly the shares left.
6. **Cancel across client ids.** The agent talks to IB as client id 17
   (`ib_client_id`). Approve an entry far enough from the market that it stays working.
   Then stop the agent, change `ib_client_id` to 18, start it, and send `/halt`. Set it
   back to 17 afterwards.
   - Look for: `/halt` reports the entry cancelled, and TWS shows it gone, even though a
     different client id placed it. Also try it once with the same id after a plain
     restart.
7. **Spread fills.** When a debit spread (combo) fills.
   - Look for: whether IBKR reports one fill for the combo or one per leg, and that
     `/positions` and the fill messages look right.
8. **Liquidity data.** Run `PM_PAPER=1 uv run pytest -m paper -v` with IB Gateway up
   (read-only; it places no orders). Then watch the proposals job for a few days.
   - Look for: the paper tests pass (SPY average daily volume above 10 million shares).
     In `logs/pm-agent.log`, `candidate ... dropped at limits` lines should not keep
     saying `average daily volume ... is below` or `open interest ... is below` (or
     `unknown`) for big, active names. If they do, the units or the data are wrong.
9. **Gateway restart.** Let IB Gateway's daily restart happen, or restart it yourself.
   - Look for: `IB gateway disconnected ...` and then `IB reconnected after ...;
     reconciled`. **No** `UNPROTECTED` or re-armed stop messages when nothing changed.

---

## 7. Operations

### Start and stop with launchd

1. Edit `ops/com.pm-agent.plist`: replace `/Users/YOU/FinDev/pm-agent` with your project
   folder and `/Users/YOU/.local/bin/uv` with the output of `which uv`.
2. `mkdir -p logs`
3. `cp ops/com.pm-agent.plist ~/Library/LaunchAgents/`
4. Start: `launchctl load ~/Library/LaunchAgents/com.pm-agent.plist`
5. Stop: `launchctl unload ~/Library/LaunchAgents/com.pm-agent.plist`

launchd restarts the agent if it crashes, not after a normal stop. A stop is graceful:
approved orders being sent get 30 seconds to finish, then Telegram and IB disconnect.

To run it by hand instead (for example to watch it): `uv run python -m pm_agent` in the
project folder. Ctrl-C stops it.

### Logs and records

- `logs/pm-agent.log`: the main log. Rotates at 10 MB and keeps 5 old files.
- `logs/launchd.out.log` and `logs/launchd.err.log`: console output and crash traces.
  They repeat the main log and are **not rotated**: empty them now and then.
- `data/pm-agent.sqlite`: every proposal, decision, order, fill, NAV and journal.

### IB Gateway, IBC and the daily restart

- IB Gateway restarts once a day. Set its restart time outside US market hours (IBC
  config, or Configure > Settings > Lock and Exit). The agent pauses its jobs, reconnects
  by itself, and checks fills, orders and stops before anything runs again.
- If IB is down for more than 5 minutes during market hours, you get an alert.
- IBKR sometimes asks for a full new login (often weekly, with a phone approval for
  live accounts). If Telegram keeps saying the gateway is down, look at IB Gateway.

### What the Telegram alerts mean

| Message starts with | Meaning | What to do |
|---|---|---|
| `UNPROTECTED ... → re-armed stop` | A stop was missing; the agent placed a new one. | Glance at TWS. |
| `UNPROTECTED ... re-arm failed` / `re-arm rejected, manual action` | A position may have **no stop**. | Place a stop by hand in TWS now. |
| `UNPROTECTED? ...` | A stop was cancelled or a check failed. | Check the position's stop in TWS. |
| `UNPROTECTED/OVER-COVERED ... check manually` | The agent will not change the stops itself. | Compare position and stops in TWS; fix by hand. |
| `OVER-PROTECTED ...` | Stops covered more than held; the agent resized them. | Nothing, or glance at TWS. |
| `Reconcile: the agent's fills say ... but IB confirms ...` | **Position mismatch** between the agent's records and IBKR. IBKR's number is used. | Check the position in TWS; see section 5. |
| `Unknown agent order ...` / `... is live at IB but its proposal is ...` | An agent-tagged order the agent does not expect. Left alone. | Check it in TWS; cancel it if unwanted. |
| `IB gateway disconnected` / `DOWN` / `reconnected` | Connection news. Stops at IBKR stay live. | Only act if it stays down. |
| `STOPPED: ...` | Wrong account or mode. Jobs stopped. | Fix, then unload and load. |
| `HALT latched: drawdown ...` | Down 10% from the peak. No new entries. | Decide; `/resume` lifts it and resets the peak. |
| `AUTO-CLOSE ...` | An option was closed 1 trading day before expiry. | Nothing; check the fill. |
| `REJECTED by IB: ...` / `CANCELLED at IB: ...` | IBKR refused an agent order, or it was cancelled outside the agent. The message says what filled. For an exit, the position is still held. | Read IBKR's reason; re-propose or act by hand. |
| `EOD: entry ... has no live order at IB` | An entry vanished at IBKR without a message reaching the agent. | Check the order history in TWS. |
| `FAILED ...` / `Job ... failed` | Something did not happen. Nothing was sent unless it says so. | Read the message; check the log. |

### Stop everything quickly

1. Send **`/halt`**. No new entries; unfilled entries are cancelled. Stops and exits stay.
   If IB is down at that moment, the cancel happens as soon as it reconnects.
2. Unload launchd: `launchctl unload ~/Library/LaunchAgents/com.pm-agent.plist`.
3. Your stops stay at IBKR (GTC) while the agent is off. To close positions, do it by hand
   in TWS or IBKR Mobile, and **cancel the agent's `pm-...:stop` orders afterwards**.

### Tests

- `uv run pytest -q`: the unit tests. No IBKR or Telegram needed.
- `PM_PAPER=1 uv run pytest -m paper -v`: read-only checks against a running paper
  gateway. They place no orders.

---

## 8. Before going live: your decisions

- [ ] At least 4 weeks of paper approvals and fills, and every item in section 6 checked.
- [ ] **Stock price tolerance** (`price_tolerance_stock_pct`, 0.5%): keep, widen, or
      allow below-market pullback entries?
- [ ] **`/resume` resets the drawdown high-water mark** to the current NAV. Is that what
      you want, or should the old peak stay?
- [ ] **The limits** in `config/limits.yaml`: risk per trade, position size, number of
      positions, daily loss and drawdown halts.
- [ ] **Futures stay off** until NAV is at least 15,000 USD (`futures_enabled`,
      `futures_min_nav_usd`).
- [ ] Margin or cash account, your options trading level, long-only stocks, and the
      automatic close of options before expiry.
- [ ] **Option tick sizes and contract choice.** Option limit prices are rounded to the
      cent, and Claude picks the contract itself (only the expiry floor is checked). Decide
      whether that is acceptable, or ask for tick rounding from IBKR's contract details
      and code-side contract selection first.
- [ ] Then, and only then: `mode: live`, `live_trading: true`, `market_data: live`
      (with the subscriptions above), `ib_port: 4001`, IB
      Gateway on the live account, and restart.

Claude is not a licensed advisor. These are your calls.

---

## 9. Known limitations (v1)

- If you sell the agent's shares by hand, that symbol stays blocked for new agent entries.
  There is no command to clear it yet. Its stop also stays live until you cancel it.
- No adding to positions (one lot per instrument). Trims are not yet verified
  on paper (section 6, item 5). Stop moves are advice only.
- Below-market "pullback" stock entries are dropped by the 0.5% price tolerance.
- After an outage longer than a day, fills from earlier days are not caught up. You get a
  mismatch message and fix it by hand.
- Full stop checks (including shrinking stops that cover too much) run at start-up, after
  a reconnect and once a day after the 15:55 cancel. An over-sized stop after a
  part-filled entry can stay until then.
- The drawdown halt is checked at the scheduled jobs and before each entry is sent, not
  continuously during the day.
- Option limit prices are rounded to the cent, not to each option's tick size. IBKR may
  reject some option orders; you get a `REJECTED by IB: ...` message with IBKR's reason.
- Claude picks option contracts (strike and expiry) without seeing the option chain. The
  code refuses expiries within 5 trading days, but a strike may not exist or may be
  illiquid; IBKR or the liquidity limits then reject it.
- Credit spreads cannot trade even if you allow them. They are off by default.
- `config/sp100.txt` and `config/econ_calendar.yaml` are maintained by hand and were
  written from memory.
- A repeating error can send many Telegram messages; they are not rate-limited.
- Dry-run mode tests proposal quality only. It has no simulated portfolio.
