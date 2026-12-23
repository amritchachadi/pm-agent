# Open-source trading models: what could plug into pm-agent

Checked 2026-12-23 against each project's own repo, model card or paper. Results marked
"their claim" were not reproduced.

## Who is "NIH"?

Not identified. No trading-model release by an organisation called NIH turned up in web
search, on Hugging Face or on GitHub, and nothing links the US National Institutes of
Health to one. It may be a mishearing. Names considered:

- **NVIDIA**: announced several open models on 2026-12-01, but no trading model was found.
  It publishes [Kumo-Forecast](https://huggingface.co/nvidia/Kumo-Forecast) (general
  forecasting) and a [portfolio optimiser](https://github.com/NVIDIA-AI-Blueprints/portfolio-optimization).
- **KiT**: a real, recent trading-model release (below) with a similar-sounding name.
- **MIT**: no release found; many trading repos use the MIT *licence*.

These are guesses. Only the user can settle it.

## Candidates

| Model | Predicts | Licence | Weights | Input | Compute | Last activity | Training data ends |
|---|---|---|---|---|---|---|---|
| [Chronos-3](https://huggingface.co/amazon/chronos-3-base) (Amazon) | Quantiles of any series | Apache-2.0 | Yes, 50 MB to 3 GB | Any frequency | tiny to small run on CPU | Dec 2026 | **2025-01-15**, stated |
| [Kronos](https://github.com/shiyu-coder/Kronos) | Future OHLCV bars | MIT | Yes, small 99 MB + tokenizer 16 MB | OHLCV, up to 512 bars | 24.7M params; CPU should do | Apr 2026 | **June 2024**, [paper](https://arxiv.org/abs/2508.02739) |
| [KiT](https://github.com/Luciferbobo/KiT) (UCLA / Southeast Univ. authors) | Sampled OHLCV paths, 20 bars ahead on daily | Code AGPL-3.0; none stated for [weights](https://huggingface.co/Lucifer744/KiT_model) | Yes, 1.1 GB each | OHLCV, 250 daily bars; US, A-shares, crypto | CUDA GPU required per README | Dec 2026 | **2025-12-31** or 2026-04-10, by checkpoint |
| [EXAONE Forecast for Finance](https://huggingface.co/LG-AI-Research/EXAONE-Forecast-for-Finance-1.0) (LG) | Quantiles | **Weights non-commercial** | Yes, 809 MB | Any, 512 points | CPU for small jobs | Oct 2026 | Synthetic data only |
| [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch) (Google) | Quantiles | Apache-2.0 | Yes, 925 MB | Any | 200M params | Dec 2026 (repo) | 2022 to 2023 for two sources, not stated for the rest |
| [FinCast](https://huggingface.co/vincent05r/FinCast) | Price path | Apache-2.0 | Yes, 4.0 GB | Any | Heavy for this Mac | Jun 2026 | Not on the card |
| [TailDART](https://github.com/jjchat/taildart) | Price path | **None stated** | Paper says yes | Any | 2.7M params | Nov 2026 | Not checked |
| [Aurora-R1](https://huggingface.co/austin-starks/Aurora-R1) | Writes strategy code (LLM adapter) | Apache-2.0 | Yes, 62 MB + a large base model | Prompts | GPU | Dec 2026 | 2023-12-29 (its own bars) |
| [Qlib](https://github.com/microsoft/qlib) (Microsoft) | Return ranks; toolkit, not a model | MIT | No, train it | OHLCV factors | CPU | Dec 2026 | Yours to set |

[TradingAgents](https://github.com/TauricResearch/TradingAgents) is an LLM agent
framework. It overlaps what pm-agent already does and adds no forecast signal.

### How good is the evidence?

- **Independent evidence is discouraging.** [Re(Visiting) Time Series Foundation Models in
  Finance](https://arxiv.org/abs/2511.18578), on daily data for 2001 to 2023: off-the-shelf
  models "generally perform poorly", CatBoost is a hard baseline, and every specification
  in its cost tables loses money at 40 bp a day on positions.
- **Kronos**: its own test starts July 2024, after training ends. The backtest is on
  Chinese A-shares, not US large caps.
- **KiT**: claims daily RankIC 0.117 against 0.105 for Kronos-base, over about 100 days
  (2026-01-01 to 2026-04-10). Cautions:
  - The backtest covers May 2025 to April 2026, but the released weights were trained to
    2025-12-31 or 2026-04-10. Unless a separate earlier model was used, most of that
    backtest is inside the training data.
  - It is A-shares only, and buys at the same close the signal is computed from.
  - In the README return table several baseline rows do not average to their own "Mean"
    column (Chronos-2: the cells average 0.034, the table says 0.005). Minus signs were
    probably lost. Do not read those rows at face value.
- **EXAONE**: strong claimed benchmark ranks and little leakage risk, but the weights are
  limited to non-commercial research and education. Unsuitable for an agent meant to trade.
- **Aurora-R1**: its own card says "not profitable on average": -1.35% against +5.15% for
  buy-and-hold in its blind test.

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

## Shortlist

| # | Model | Job | Why |
|---|---|---|---|
| 1 | Chronos-3 mini (93 MB) | Volatility and range | Best licence, stated cutoff, nearly two years of clean data, runs on this Mac; volatility is far more predictable than direction |
| 2 | Kronos-small (115 MB with tokenizer) | Rank screen hits | Finance-specific, MIT, longest clean window |
| 3 | KiT-L, 2025-12-31 weights (1.1 GB) | Rank, only if Kronos shows something | US daily bars and the right horizon, but needs a GPU, has under a year of clean data and no stated weight licence |

Do not wire any of them into the agent until it passes the test below.

## Test plan (offline)

`pm_agent.research.forecast_eval` scores forecasts read from a CSV. The model runs in its
own environment, so no model code or weights enter this repo. It refuses forecasts dated
inside the training period and scores all models on the same rows.

| | Chronos-3 mini | Kronos-small, then KiT |
|---|---|---|
| Window | 2025-01-16 to now | Kronos 2024-07-01 to now; KiT 2026-01-01 to now |
| Target | 20-session realised volatility | 20-session return from the next open |
| Baselines | Trailing 20-day, EWMA, HAR, **implied volatility** | The current 6-month momentum; also a tree model trained on data before the window (not built) |
| Metrics | QLIKE, error and bias in vol points | Rank IC, top-5 return net of costs |
| Costs | None (no trades) | 10 bp per unit traded; repeat at 5 and 20 |
| Pass | 95% interval of the QLIKE difference below zero against HAR, and against implied vol where available | IC and net excess both above momentum, with an IC interval above zero |

Limits to state with any result:

- `config/sp100.txt` is today's membership, so past returns are flattered (survivorship).
  Comparing models on the same names reduces this but does not remove it.
- Overlapping 20-day windows give few independent periods: about 30 for Kronos and 12 for
  KiT. KiT's window is too short to prove skill, only to show failure.
- Run with a fixed seed and settings chosen before looking at the test window.

## What was run

No model was run: downloading weights, their packages and price history needs the user's
OK. The harness was run with its baselines only, on the vendor option sample already on
this machine (SPX, SPY, TSLA and KO, July to December 2022).

20-session volatility, 56 dates, 224 rows. Lower QLIKE is better; the last column is the
difference to trailing volatility.

| Forecast | QLIKE | Mean error (vol pts) | Difference, 95% interval |
|---|---|---|---|
| Implied volatility | 0.041 | 3.9 | -0.091 [-0.144, -0.038] |
| EWMA | 0.113 | 5.5 | -0.019 [-0.036, -0.003] |
| Trailing 20-day (shown to the LLM today) | 0.132 | 5.8 | |
| HAR | 0.257 | 8.3 | +0.125 [+0.059, +0.192] |

At 10 sessions (76 dates) the order is the same. Reading:

- Implied volatility was clearly the best forecast, and the agent already fetches it
  (`Broker.implied_vol`). A model has to beat that, not just trailing volatility.
- HAR did badly. It had only a few dozen dates to learn from; expect better on two years.
- This is a check of the harness, not evidence about the market. SPX and SPY are the same
  bet, 56 overlapping dates hold about four independent windows, so the intervals are too
  narrow, and it covers one half-year.

```bash
uv run python -m pm_agent.research.forecast_eval sample data/research/sample_2022H2/options_sample_2022H2.zip
```
