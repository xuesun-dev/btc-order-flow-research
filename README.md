# BTC Order Flow Research

Order flow features and a cost-aware signal test, built from 49.4 million aggregated trades
on the BTCUSDT perpetual (Binance, 1–7 December 2026).

**Result: none of the three signals tested was reliably profitable after costs.** The project shows how
the features are built and how a signal is checked before anyone trades it.

![Footprint chart](figures/footprint.png)

## What it builds

- **Delta and CVD** from the aggressor side of every trade
- **Session VWAP**, reset at 00:00 UTC
- **Footprint**: aggressive buy and sell volume at each $10 level in each 5-minute bar
- **Volume profile** with point of control and 70% value area

![Price, VWAP and CVD](figures/overview.png)

## Signals tested

| Signal | Rule |
|---|---|
| CVD divergence | Price closes at a new high but CVD does not: sell. Mirror rule at new lows: buy |
| Delta momentum | Follow a bar whose delta is more than 2 standard deviations from its recent average |
| Stacked imbalance | Follow three or more consecutive price levels with a 3:1 diagonal imbalance |

## Method

- A signal uses data up to the bar close. The trade enters at the **next** bar's open.
- Costs are 12 bps per round trip: an assumed 5 bps fee and 1 bp slippage on each side.
- Lookback and holding time are chosen on 1–4 December only, then checked on 5–7 December.
- Each result is compared with 5,000 sets of random entries that have the same long/short mix. BTC fell
  sharply this week, so a signal could look good just by being short.

## Results

| Signal | Sample | Trades | Gross, bps | Net, bps | Random entries that did as well or better |
|---|---|---|---|---|---|
| CVD divergence | In-sample | 36 | -5.7 | -17.7 | 61% |
| | Out-of-sample | 30 | -5.9 | -17.9 | 61% |
| Delta momentum | In-sample | 50 | +11.5 | -0.5 | 28% |
| | Out-of-sample | 39 | +15.3 | +3.3 | 28% |
| Stacked imbalance | In-sample | 129 | +11.1 | -0.9 | 15% |
| | Out-of-sample | 95 | -22.3 | -34.3 | 98% |

![Results](figures/results.png)

Delta momentum was slightly positive out-of-sample, but 28% of random-entry sets did at least as well,
so this is not evidence of an edge. All parameter combinations are in `results/parameter_grid.csv`.

## Limits

- One week of data in one unusual market. BTC fell from about 59,600 to 40,800 before recovering to 47,400.
  This is enough to test the code and method, not to accept or reject a strategy.
- Slippage is a fixed assumption. It was probably higher during the fastest moves.
- Funding payments are not included.

## Data checks

Trade IDs are continuous, timestamps are in order, and no minute is missing. Five unit tests cover the
aggressor side, chunk merging, the volume profile, entry timing and look-ahead bias.

## Run it

```
pip install -r requirements.txt
# download the data first: see data/README.md
python research.py
python figures.py
python -m pytest tests
```

Author: Sun Xue
