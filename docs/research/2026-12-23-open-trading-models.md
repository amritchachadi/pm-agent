# Open-source trading models: what could plug into pm-agent

Checked 2026-12-23 against each project's own repo, model card or paper. Results marked
"their claim" were not reproduced.

## What we learnt

1. **No open model tested earned a place in the agent.** FinText failed at ranking stocks,
   IBM TTM failed on volatility. Chronos-3 mini passed the committed volatility test, but
   its lead over a better simple regression is within noise.
2. **The agent's own volatility input is the weak spot.** The trailing 20-day figure was
   the worst forecast tested. A regression on 5-day, 22-day and 1-year volatility had 35%
   lower loss (QLIKE). The 1-year term was added after seeing results, so confirm it on new
   data.
3. **The baseline decides the verdict.** Chronos-3 looked like a clear win until the
   regression was given the same long history. Try to break a pass before trusting it.
4. **Plain 6-month momentum is unproven here too.** Its link to later returns was not above
   zero on these 100 stocks since 2024. The agent's full screen was not tested.
5. **New does not mean usable.** Several 2026 releases are non-commercial, need CUDA, or
   were trained on data too recent to test fairly. Independent studies are mostly negative.
6. **This universe is small.** With 100 large caps and about three years of clean data, a
   correlation with returns below about 0.04 cannot be told from luck, so testing more
   ranking models now would probably settle nothing.

Still open: whether any forecast beats implied volatility on single stocks. No history of
it was available, so the agent would have to start recording it.

## What the evidence says

Ranked by independent evidence, not by release date or by the authors' own benchmark.

1. **Volatility.** [Brini, Nov 2026](https://arxiv.org/abs/2607.05291) tested nine foundation
   models against eight classical ones on 50 assets, 40 of them US stocks. As a class the
   foundation models did not win. Six never beat a log-HAR regression. Only IBM's TTM
   (r2.1, 0.9M parameters) beat it at every horizon, "by a narrow margin" worth a few basis
   points a year. Chronos-Bolt was 18% worse at 22 days.
2. **Returns, intraday.** A [preregistered study, Nov 2026](https://arxiv.org/abs/2611.12141)
   on index futures: 0 of 160 combinations of five foundation models beat "no change".
   Kronos was tested separately.
3. **Returns, daily, US stocks.** [Rahimikia et al.](https://arxiv.org/abs/2511.18578):
   off-the-shelf models do poorly; models trained on stock returns do better before costs;
   the signal is weaker in large caps, which is what pm-agent trades.
4. **FinVerse** ([Aug 2026](https://arxiv.org/abs/2608.03259)) ranks 43 models on financial
   data: Reverso Small first, Chronos-2 Synth second. General benchmark rank was a poor
   guide (correlation 0.43). Its test starts in 2020, inside the training period of many
   models, and it comes from LG, whose own EXAONE model later claimed first place on it.

No independent test of Chronos-3, KiT, TimesFM 3 or Timestral on stocks was found.

## Candidates

### Finance-specific

| Model | Released | Licence | Weights | Training ends | Runs here? | Verdict |
|---|---|---|---|---|---|---|
| [FinText Chronos-small US 2023](https://huggingface.co/FinText/Chronos_Small_2023_US) | Nov 2025 | Apache-2.0 | 185 MB | **2023**, US stock returns 1990 to 2023 | Yes, slowly | **Tested, failed**. Only model found that is trained on US stocks, dated and permissive |
| [Kronos-small](https://github.com/shiyu-coder/Kronos) | Jun 2025 | MIT | 115 MB with tokenizer | **June 2024** | Should | Not tested; low priority after the FinText result |
| [KiT-L](https://github.com/Luciferbobo/KiT) | Oct 2026 | Code AGPL-3.0, weights unstated | 1.1 GB | 2025-12-31 or 2026-04-10 | README asks for CUDA | Newest; see cautions |
| [EXAONE Forecast for Finance](https://huggingface.co/LG-AI-Research/EXAONE-Forecast-for-Finance-1.0) | Sep 2026 | Weights **non-commercial** | 809 MB | Synthetic only | Small jobs | Ruled out by licence |
| [FinCast](https://huggingface.co/vincent05r/FinCast) | Aug 2025 | Apache-2.0 | 4.0 GB | Not on the card | Too big | Out |
| [TailDART](https://github.com/jjchat/taildart) | Nov 2026 | None stated | In repo, per paper | Not checked | Likely | Out: no licence |
| [Aurora-R1](https://huggingface.co/austin-starks/Aurora-R1) | Dec 2026 | Apache-2.0 | 62 MB + large base | 2023 | No | Out: "not profitable on average" by its own card |
| [ULTRON OHLCV](https://huggingface.co/Ultron28/ohlcv-transformer) | Oct 2026 | Apache-2.0 | 4.8 GB | 2023, 1-minute bars | No | Out: intraday |

### General time series

| Model | Released | Licence | Weights | Training ends | Runs here? | Verdict |
|---|---|---|---|---|---|---|
| [TTM r2.1](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2) (IBM) | Jan 2025 | Apache-2.0 | 3.4 MB | Unpublished; weights dated 2025-01-31 | Yes, seconds | **Tested, failed**. Best independent evidence on volatility |
| [Chronos-3 mini](https://huggingface.co/amazon/chronos-3-mini) (Amazon) | Nov 2026 | Apache-2.0 | 93 MB | **2025-01-15** | Yes | **Tested, passed**, but no proven edge over a better regression |
| [TTM r3](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r3) (IBM) | May 2026 | Apache-2.0 | 5.7 MB | Not on the card | Yes | Newer, but untested on volatility and little clean data |
| [t0-gamma](https://huggingface.co/theforecastingcompany/t0-gamma) | Oct 2026 | Apache-2.0 | 1.0 GB | Not found | Built for Apple chips too | Strong general scores, no finance evidence |
| [TiRex-2](https://huggingface.co/NX-AI/TiRex-2) | Jun 2026 | Apache-2.0 | 330 MB | Not found | Yes | TiRex 1.1 led FinVerse on point forecasts; v2 has a short clean window |
| [Timestral](https://huggingface.co/mistralai/Timestral-123M) (Mistral) | Oct 2026 | Modified MIT | 490 MB | Not found | Likely | No finance evidence |
| [Simons](https://huggingface.co/abel-lab/Simons-297M) | Oct 2026 | OpenMDW-1.1 | 1.2 GB | **October 2026** | Yes | Cannot be back-tested fairly yet |
| [Toto 2.0](https://huggingface.co/Datadog/Toto-2.0-313m) (Datadog) | Apr 2026 | Apache-2.0 | 1.3 GB | Not found | Likely | Built for server metrics; Toto 1 lost to log-HAR |
| [Reverso](https://github.com/shinfxh/reverso) | Apr 2026 | MIT | 2 MB (small) | Not found | **No**, needs CUDA | FinVerse winner, cannot run here |
| [TimesFM 3.0](https://huggingface.co/google/timesfm-3.0-pytorch) (Google) | Aug 2026 | **Non-commercial** | 1.3 GB | 2022 to 2023 where stated | Yes | Out by licence. [2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch) is Apache-2.0 but lost to log-HAR at 5 and 22 days |
| [TimeH2O](https://huggingface.co/h2oai/timeh2o-v1) (H2O.ai) | Oct 2026 | **Non-commercial** | not checked | Not found | Unknown | Out by licence |

No released, pretrained model built to *rank* US stocks against each other was found.
Recent papers ([LEXICON, Dec 2026](https://arxiv.org/abs/2612.23417)) report good S&P 500
results but I found no weights. [Qlib](https://github.com/microsoft/qlib) (MIT) is the main
toolkit for training one yourself.

KiT cautions: its published backtest (May 2025 to April 2026) overlaps the training period
of both released checkpoints, covers Chinese shares only, and buys at the close used for the
signal. Its README return table has baseline rows that do not average to their own "Mean".

## Where a signal could enter pm-agent

The agent works on daily bars, holds for days to weeks and buys S&P 100 names long only.
Intraday models do not fit. Two points fit, both before the LLM and neither touching
sizing, limits or approval:

1. **Risk range**: a `forecast` entry beside `technicals` in the thesis context
   (`PMCycle.morning`, `cycle.py`), e.g. forecast 20-day volatility and price range. It
   lets the memo and risk officer judge whether stop and target are realistic.
2. **Ranking**: reorder the hits from `screen()` before `morning` turns them into ideas.
   Only the first `2 * max_proposals_per_cycle` ideas get a memo, so order matters.

`BARS_DAYS` is 250. That suits KiT; Kronos and Chronos can use more.

Side observation: `screen()` sorts momentum hits (scored by 6-month return) and pullback
hits (scored in ATRs) in one list although the scales differ. Its docstring says this is as
specified. A ranking model should be compared within each type as well as overall.

## Results

Run on 2026-12-23 under the [protocol](2026-12-23-model-test-protocol.md), which was
committed first. Yahoo daily prices, 100 of today's S&P 100 members.

### Volatility, next 20 sessions

93 weekly forecast dates from 2025-01-16, 9,300 rows. QLIKE: lower is better.

| Forecast | QLIKE | Mean error (vol pts) | Against HAR, 95% interval | Against log-HAR |
|---|---|---|---|---|
| Trailing 20-day (what the LLM sees today) | 0.423 | 10.4 | +0.054 [0.018, 0.093] | worse |
| HAR | 0.369 | 8.9 | | worse |
| EWMA | 0.337 | 9.7 | -0.032 [-0.067, 0.007] | worse |
| TTM r2.1 | 0.323 | 8.4 | -0.046 [-0.096, 0.025] | +0.028 [-0.037, 0.134] |
| Chronos-3 mini, secondary set-up | 0.310 | 8.4 | -0.059 [-0.096, -0.012] | +0.015 [-0.042, 0.095] |
| log-HAR | 0.296 | 9.3 | -0.074 [-0.125, -0.026] | |
| **Chronos-3 mini, primary** | **0.248** | 9.2 | **-0.121 [-0.183, -0.058]** | **-0.048 [-0.077, -0.017]** |
| *log-HAR with a 1-year term (added later)* | *0.277* | *8.5* | | |

- **Chronos-3 mini passes the committed test**, against HAR and the harder log-HAR.
- **TTM fails it.** Its interval against HAR includes zero.
- **The pass does not survive a better baseline.** After seeing the result I added each
  stock's one-year volatility to the regression, because Chronos-3 can see that history and
  the baseline could not. Chronos-3's lead shrinks to -0.029 [-0.080, 0.011], which
  includes zero, and its typical error is larger (9.2 against 8.5 points). This check was
  chosen afterwards, but it makes the test harder, not easier.
- Both rank stocks by coming volatility equally well (0.66 and 0.67; plain log-HAR 0.53).

**Implied volatility.** Not tested for single stocks: Yahoo has no history of it. On the
S&P 500 alone, against VIX, no model did better than VIX: Chronos-3 was worse by 0.088
[-0.013, 0.201]. That is one series with about 23 independent months, so it settles little.

What this means: the cheapest real improvement found is not a model. The trailing 20-day
figure in `technicals.snapshot` was clearly the worst forecast, and a three-term regression on data the
agent could fetch beats it by a third without PyTorch. It needs over a year of bars, more
than the 250 the agent fetches now.

### Ranking, FinText Chronos-small US 2023

145 weekly dates from January 2024; 37 non-overlapping 20-session periods for returns.

| Ranking | IC, 95% interval | Top 5 net of 10 bp, per 20 sessions | Excess over the average stock |
|---|---|---|---|
| FinText | 0.008 [-0.030, 0.045] | 1.51% | 0.23% |
| 6-month momentum | -0.019 [-0.075, 0.031] | 2.21% | 0.93% |

- **FinText fails.** Its IC interval includes zero and its top 5 earned less than
  momentum's. At 5 and 20 bp the order is the same. In extra checks, momentum's top 5 led
  from three of four starting weeks, and FinText's IC at one day ahead, the horizon it was
  trained for, was also indistinguishable from zero (0.013 [-0.009, 0.035]). In 2026 its
  IC was negative.
- **Momentum is not proven either.** Its IC is not above zero, and its excess return
  interval runs from -1.9% to +3.8%. This tests plain 6-month return, not the full screen
  with its trend filters and pullbacks.
- The test cannot detect an IC much below 0.04, so a small real edge could be missed.

## Shortlist

| # | What | Job | Status |
|---|---|---|---|
| 1 | log-HAR with a 1-year term (not a foundation model) | Replace trailing volatility as the risk-range input | Best value; confirm on new data, since it was added after seeing results |
| 2 | Chronos-3 mini | Same job | Passed, but no proven edge over 1. Keep as a challenger |

No ranking model makes the list. Kronos-small and KiT were not tested. With 100 large caps
and this little clean data, a test would probably be inconclusive for them too, so I would
not spend time on them now.

Before wiring anything in: record the agent's own implied volatility each day, so the bar
that matters most, implied volatility on single stocks, can be tested.

Caveats: today's index members only (survivorship), one stretch of about 22 months, and
overlapping 20-day targets.

## Reproduce

`scripts/forecast_models.py` writes the forecasts in a separate environment and
`python -m pm_agent.research.forecast_eval` scores them. Weights, prices and that
environment live in the git-ignored `data/research/models/` of this worktree. The harness
was first checked on the 2022 option sample already on this machine, where implied
volatility beat every simple baseline (four symbols, 56 dates, so weak evidence).
