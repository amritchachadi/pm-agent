# Model test protocol

Written and committed before any model was run. The pass criteria are those of the test
plan in `2026-12-23-open-trading-models.md`, unchanged. This file only fixes how each
model is fed and which numbers count.

## Data

Yahoo Finance daily bars from 2022-01-01: `config/sp100.txt`, `^GSPC` and `^VIX`, prices
adjusted for splits and dividends. Today's index members only, so there is survivorship
bias. A symbol is dropped if it lacks a price on any session since 2022-01-03.

Forecasts are made after the close of every 5th session from 2025-01-16 (volatility) or
2024-01-02 (ranking). Horizon: 20 sessions. Context: all bars since 2022, at most 512.

## Volatility: Chronos-3 mini and TTM r2.1

- **Chronos-3, primary**: context is squared daily log returns in percent; the model
  forecasts their 20-day sum; the forecast is the mean over its quantiles, annualised.
- **Chronos-3, secondary**: context is the trailing 20-day volatility series; the forecast
  is the median at step 20, which is exactly the target.
- **TTM, primary**: the same trailing 20-day volatility series, point forecast at step 20.
  This is closest to how the independent study fed it.
- Baselines: trailing 20-day, EWMA, HAR, and `log_har` (HAR with a bias correction, added
  here before any result because uncorrected HAR flatters models).
- **Pass**: 95% interval of the QLIKE difference below zero against HAR, on the primary
  specification, on the S&P 100 panel. The same against `log_har` is reported and is what
  I would act on.
- **Implied volatility**: Yahoo has no history of it for single stocks, so that bar can
  only be tested on the S&P 500, against VIX. The stock panel leaves it untested.

TTM's weights are dated 2025-01-31 and its data cutoff is not published. The window starts
two weeks before that date; the effect is negligible.

## Ranking: FinText Chronos-small US 2023

- Context is the last 512 daily returns less the S&P 500 return, a stand-in for the
  returns over the risk-free rate it was trained on. Score: the sum over 20 steps of the
  mean of 20 sampled paths. Seed 0.
- Entry at the next session's open, held 20 sessions. Costs 10 bp per unit traded.
- **Pass**: IC and net excess return of the top 5 both above 6-month momentum, with the
  IC interval above zero.
- It was trained to forecast one day ahead with daily rebalancing. A 20-day use is ours.

No other settings will be tried to improve a result.
