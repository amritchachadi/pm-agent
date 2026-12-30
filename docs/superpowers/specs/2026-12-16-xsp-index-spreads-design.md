# Rules-based XSP debit spreads: design

Date: 2026-12-16 · Status: approved by the owner 2026-12-16 · Extends `2026-12-07-pm-agent-design.md`

## 1. Intent

The owner does not trust the agent's stock picks and wants to move to derivatives, with
few parameters and no overfitting. This design replaces LLM stock selection with one fixed
index-options rule, and tests that rule on real option prices before it trades, even on paper.

**What to expect.** This is S&P 500 exposure with a capped loss per trade. It is not a
market-beating signal, and none was found (§3). On modelled prices, one $3-wide spread at a
time earned a median of about **$157 a year** on a $5,400 account from 2007 to 2026, with
roughly **four trades a year**. At this account size the value is a tested, scalable
process, not income.

## 2. Goals, non-goals, anti-goals

**Goals**
- A trade chosen entirely by rule: same inputs, same trade.
- A backtest on real bid/ask quotes, with pass marks fixed before the first run.
- A reusable validation module: purged K-fold with embargo, walk-forward, block bootstrap,
  deflated Sharpe ratio and a log of every variant tried.
- The existing owner approval on Telegram and the existing hard limits stay in force.

**Non-goals**
- Short volatility, strangles, iron condors, micro futures, intraday trading.
- Market timing. Trend and VIX term-structure filters did not improve results (§3).
- Predicting S&P returns with Kalman, ElasticNet or any other model.

**Anti-goals**
- Claude choosing, sizing or vetoing a trade.
- Changing the rule after seeing results and reporting the new version as the test.
- Paying for data, or writing agent code, before the free checks in Phase 0 pass.

## 3. Evidence so far

Exploratory tests run on 2026-12-15 and 16 with S&P 500, VIX and Cboe index history from
the Gateway. Option results use **modelled** prices: VIX-based volatility with a skew fitted to one
day's XSP quotes. They are good enough to reject ideas, not to approve one.

| Tested | Result |
|---|---|
| Volatility premium | [Dew-Becker & Giglio 2026](https://www.dew-becker.org/documents/option_decline.pdf): no significant alpha after 2012. Cboe's condor index trailed T-bills by 1.7% a year since 2016 |
| HAR forecast vs VIX as an entry signal | No improvement in any of three Cboe option-selling indices |
| HAR+VIX as a volatility forecast | Best of those tested, only just ahead of VIX alone |
| Kalman trend | 0.995+ correlated with a moving average at useful speeds |
| ElasticNet, fractional differencing | Out-of-sample R² of 0.002 over 179 months |
| 200-day trend filter, VIX/VIX3M filter | No reliable Sharpe improvement |

Spread structures, one contract at a time, back to back, held to settlement, $0.05 per leg
slippage and $0.65 per leg commission. Each figure is the median over weekly start dates,
December 2006 to December 2026; drawdown ranges are across start dates.

| Days to expiry | Width | Trades/yr | Net $/yr | Sharpe | Same-size S&P Sharpe | Max drawdown, % of $5,400 |
|---|---|---|---|---|---|---|
| 35 | $3 | 10 | 218 | 0.47 | 0.51 | 25 (21 to 37) |
| 35 | $5 | 10 | 447 | 0.59 | 0.51 | 39 (31 to 60) |
| **91** | **$3** | **4** | **157** | **0.57** | **0.57** | **17 (13 to 21)** |
| 91 | $5 | 4 | 290 | 0.63 | 0.57 | 26 (20 to 34) |
| 182 | $3 | 2 | 106 | 0.56 | 0.63 | 10 (10 to 14) |
| 182 | $5 | 2 | 192 | 0.61 | 0.63 | 17 (14 to 23) |

Three things follow:
- **No structure reliably beats plain S&P exposure.** The differences are noise.
- **Costs favour longer expiries.** Cost per trade is fixed, so for $3-wide spreads it
  takes about 35% of gross profit at 35 days and about 20% at 91 days.
- **Width drives drawdown.** $5-wide spreads are too large for a 10% drawdown halt.

## 4. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A** | **Rules-based XSP debit spreads (owner's choice, 2026-12-16)** | Capped loss and fits the account. Market exposure only, few trades |
| B | Iron condors with a HAR vs implied volatility signal | The original request. Evidence is against it after 2012 |
| C | Micro futures trend | One MES contract is about 6.4 times NAV. Needs roughly $50k |

## 5. The rule (v1, frozen)

| Item | Rule |
|---|---|
| Underlying | XSP: cash-settled, European, PM-settled, $100 multiplier |
| Structure | Call debit spread, one expiry, strikes centred on the XSP level at entry |
| Width | $3. If not listed at that expiry, the next wider listed width up to $5 that passes the limits, otherwise no trade |
| Expiry | The listed expiry closest to 91 days, between 75 and 110 |
| Direction | Always bullish, no timing filter |
| Entry | When the sleeve is flat, at the 10:15 ET job, limit at the mid. Unfilled orders are cancelled at 15:55 and the rule runs again next session |
| Exit | None. Held to cash settlement |
| Count | One open spread until NAV supports more |

**Why a debit spread.** For European options, a bullish call debit spread has the same
payoff as a put credit spread at the same strikes. So `allow_credit_spreads: false` stays.

**Sizing.** Contracts are the lower of these two, rounded down:
- 10% × NAV ÷ (volatility forecast × dollar delta of one spread)
- risk cap × NAV ÷ (debit × 100)

The forecast is HAR+VIX: a log regression of the next 21 days' variance on daily, weekly
and monthly range-based variance plus VIX, refitted weekly on all past data with a 21-day
gap. **At $5,400 this gives one contract.** The forecast only starts to change size as the
account grows.

**Loss sizes.** The average debit is about $160 (3% of NAV), and the modelled range tops out near
$180. Four full losses in a row is about 12% of NAV, which trips the 10% drawdown halt.
The longest modelled losing streak was six. The halt stays as it is: it pauses entries
until the owner sends `/resume`.

## 6. Phases and gates

Each phase ends with a short report and the owner's decision. A failed gate stops the work.

### Phase 0: free checks
1. **Contract check.** Read from IB the XSP expiries, strikes near the money at 75 to 110
   days, minimum tick and settlement type.
2. **Cost check.** For 10 sessions, record bid and ask of both legs of the target spread at
   10:15, 12:30 and 15:00 ET. Delayed quotes are fine for measuring width.
   A separate read-only script does this, on its own IB client ID. The agent is untouched.
3. **Loader check.** Run the data loader on the vendor's free sample and compare real SPX
   spread prices with the modelled ones in §3.

**Gate:** expected slippage of at most **$0.06 per leg**, and the contract exists as
assumed. Above that, costs pass 25% of modelled gross profit. "Expected slippage" is half
the quoted leg width, which is conservative because spreads often fill nearer the mid.

### Phase 1: backtest on real prices
Data: [HistoricalData.net](https://historicaldata.net/options.html) full archive, $580, end-of-day
quotes since 2002. **The owner buys it.** It is 742 GB for all symbols, so the loader
fetches one trading day per week (about a fifth of the files), keeps only SPX and SPXW
rows, and deletes each raw file before fetching the next.
Alternative: [ALLSPX](https://historicaloptiondata.com/product/allspx-sp-500/), $849,
SPX only since 1990, with no stated refund terms or snapshot time.

Method:
- SPX and SPXW quotes divided by 10 stand in for XSP, with widths set by scaled strike. Where the
  scaled strike is not listed, use the nearest listed strikes and scale the result to $3.
- Buy at mid plus half the quoted spread per leg, or the Phase 0 figure if larger, plus $0.65 per leg.
- Settle PM expiries on the S&P close. Settle AM expiries (standard monthlies, the only
  choice in early years) on the expiry day's opening print, and report them separately.
  The opening print only approximates the official AM settlement value.
- After each settlement, enter on the next sampled day. Run every weekly start date. Report
  the median and the worst, never the best.
- Run without the 10% drawdown halt, so the gates judge the rule itself. Report separately
  how often the halt would have tripped and what pausing would have cost or saved.
- Benchmark: S&P exposure equal to the spread's dollar delta at entry, over T-bills.

**Gates, all required for the primary rule:**

| Gate | Pass mark |
|---|---|
| Value | Median net Sharpe no more than 0.10 below the same-size S&P benchmark |
| Costs | At most 25% of gross profit |
| Drawdown | Median at most 20% of a $5,400 NAV, and at most 25% for the worst start date |
| Stability | Net profit above zero in both 2002–2013 and 2014–2026 |

Declared variants, reported beside the primary rule but unable to replace it: 35 and 182
days, $5 width, strikes centred 5% below spot, and a fixed one-contract size. Promoting a
variant needs new data from after the test date.

### Phase 2: paper trading
Agent changes in §7. Runs at least six months and through two settlements. It checks fills,
settlement handling and real costs. **It cannot prove the edge:** a true Sharpe of 0.5
takes about 16 years to confirm.

### Phase 3: live
The owner's decision and configuration change only. At the 1% live risk limit a $160 debit
needs about **$16,000** of NAV. The owner should also confirm that IBKR permits XSP on their
live account, since EU retail rules can block a product with no key information document.

## 7. What gets built

**Phase 0 and 1: offline, never imported by the running agent**

| Module | Purpose |
|---|---|
| `research/chains.py` | Load vendor files, filter, validate, cache locally under `data/` (already git-ignored) |
| `research/backtest.py` | Run the rule over real quotes, with costs, settlement and the benchmark |
| `research/validation.py` | Purged K-fold with embargo, walk-forward splits, block bootstrap, deflated Sharpe |
| `research/trials.py` | Append-only log of every variant run. Starts with the tests in §3 |

**Shared by the backtest and the agent, pure functions with no I/O**

| Module | Purpose |
|---|---|
| `strategy/index_spread.py` | The §5 rule: chain, spot, NAV and forecast in; one spread and a size, or a reason for no trade, out |
| `strategy/vol_forecast.py` | The HAR+VIX forecast |

**Where purged K-fold applies.** The trade rule has nothing to fit. Purged K-fold is used to
compare volatility models, whose 21-day targets overlap. Performance is always reported
walk-forward, because K-fold trains on future data.

**Phase 2: changes to the agent**

| Area | Today | Change |
|---|---|---|
| Option lookups (`broker/ib.py`) | Treats every underlying as a stock | Support index underlyings and the XSP trading class |
| Expiry sweep (`execution/executor.py`) | Proposes a close 5 sessions before expiry and forces it at 1 | Skip cash-settled spreads owned by this rule. Everything else is unchanged |
| Settlement | Not handled: the position would just vanish | Book the cash settlement as a closing event, matched to IB, and notify the owner |
| Risk officer (`cycle.py`) | Claude can reject a proposal | For this rule, Claude writes an event note on the proposal. It cannot block, and if Claude is unavailable the proposal goes out marked "no note" |
| Reviews (`cycle.py`) | Claude can propose an exit | Skip this rule's positions. The owner can still close by hand |
| Liquidity limits (`risk/limits.py`) | Widest leg within 10% of its own price, open interest of 500 | For this rule, add: both half-spreads together at most 10% of the debit |
| Ideas (`config/mandate.yaml`) | Watchlist and stock screens | New `equity_ideas` switch, off when Phase 2 starts |

The existing 10%-of-leg test is too loose here. A $30 leg could be $3 wide, more than the
whole debit. The open-interest minimum stays, and Phase 0 records how often it would block.

**Unchanged:** owner approval of every entry, the 30-minute expiry, the limits re-check at
approval, the daily-loss and drawdown halts, paper mode, and the journal. The stock
positions and option trades already open keep their current reviews, stops and expiry
handling until closed.

## 8. Failure handling

| Event | Behaviour |
|---|---|
| Missing or crossed quote, or no listed expiry in range | No trade, reason logged and sent |
| Less than four years of price history, or a forecast outside 5% to 150% | No trade |
| One leg fills alone | Sent as one guaranteed combo order, so this should not happen. If IB reports an unmatched leg, alert the owner at once and stop new entries |
| No regime from the morning meeting | The rule still runs, with the neutral regime's budget. (Today the proposals job stops if the morning meeting has not run since a restart) |
| Agent offline at settlement | Booked at the next reconcile from IB's records |
| IB settlement differs from the expected payoff by more than $1 | Book IB's figure and alert the owner |

## 9. Testing

- The rule and forecast: table-driven unit tests, including unlisted strikes and zero size.
- Forecast leakage: changing any price after the forecast date must not change the forecast.
- Purged K-fold: no training label overlaps a test label, checked on synthetic data.
- Backtest: a hand-computed three-trade example must match to the cent.
- Agent changes: a test that non-XSP options still follow today's expiry sweep.

## 10. My calls, for the owner to check

1. 91 days and $3 wide, for lower cost share and drawdown. The price is only about four trades a year.
2. Claude's event note cannot block a trade, so paper results stay comparable with the test.
3. New stock ideas are switched off when Phase 2 starts, not before.
4. The pass marks in §6.
5. The $580 dataset over the $849 one, for its published method and refund terms.

Approving this design includes permission to download the vendor's free sample in Phase 0:
a ZIP of about 239 MB from historicaldata.net. It does not include buying anything.

## 11. Phase 0 results so far

**Vendor sample (2026-12-16).** The rule priced on all 127 trading days from July to December 2022,
using real SPX and SPXW closing quotes at one tenth scale.

| Check | Result |
|---|---|
| Contract found | Every day, $3 wide, 81 to 101 days out, PM-settled |
| Expected slippage per leg | Median $0.043, at or under $0.06 on 90% of days |
| Real debit against the model in §3 | $0.063 higher on average, about $6 a contract |
| Open interest, smaller leg | Median 35, highest 390. **Never reached the 500 minimum** |

1. **The figures in §3 are too optimistic.** The model understated how much cheaper higher strikes trade (the
   skew). Refitted to this sample with its real slippage, the primary rule earns a median
   of **$145 a year**, not $157, with a Sharpe of 0.53 against 0.57 for same-size S&P
   exposure. If skew was steeper in other years, as little as $105 and 0.38, which would
   fail the value gate.
2. **25% of gross profit is now nearer $0.05 per leg than $0.06.** The Phase 0 gate stays at $0.06 as
   approved. Phase 1's own cost gate will apply the 25% to real prices.
3. **The open-interest limit would block every trade.** Nothing changes now. If Phase 1
   passes, the owner decides whether this rule may rely on quoted width instead.

Still open: live XSP widths over 10 sessions, and the IB contract check.
