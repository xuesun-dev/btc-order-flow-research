"""
Module:       research.py
Project:      BTC Order Flow Research
Description:  Tests three order flow signals with costs, an out-of-sample split
              and a random-entry benchmark. Writes result tables to results/.
Author:       Sun Xue
Created:      2026-12-25
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import orderflow as of

ROOT = Path(__file__).resolve().parent
BAR_MINUTES = 5
FEE_BPS = 5.0           # assumed taker fee per side
SLIPPAGE_BPS = 1.0      # assumed slippage per side
COST_BPS = 2 * (FEE_BPS + SLIPPAGE_BPS)
SPLIT = pd.Timestamp("2026-12-05", tz="UTC")    # before: in-sample, after: out-of-sample
LOOKBACKS = [12, 24, 48]    # bars: 1h, 2h, 4h
HOLDS = [3, 6, 12]          # bars: 15m, 30m, 1h
N_RANDOM = 5000


# ---------- signals: value at bar t uses data up to the close of bar t ----------
def cvd_divergence(bars, lookback):
    """New price high without a new CVD high -> -1. New low without a CVD low -> +1."""
    prev_high = bars["close"].rolling(lookback).max().shift(1)
    prev_low = bars["close"].rolling(lookback).min().shift(1)
    cvd_high = bars["cvd"].rolling(lookback).max().shift(1)
    cvd_low = bars["cvd"].rolling(lookback).min().shift(1)
    short = (bars["close"] > prev_high) & (bars["cvd"] <= cvd_high)
    long = (bars["close"] < prev_low) & (bars["cvd"] >= cvd_low)
    return long.astype(int) - short.astype(int)


def delta_momentum(bars, lookback, z=2.0):
    """Follow unusually one-sided aggressive flow."""
    r = bars["delta_ratio"]
    score = (r - r.rolling(lookback).mean().shift(1)) / r.rolling(lookback).std().shift(1)
    return (score > z).astype(int) - (score < -z).astype(int)


# ---------- backtest ----------
def backtest(bars, signal, hold):
    """Enter at the next bar's open, exit after `hold` bars, one position at a time."""
    opens, sig = bars["open"].to_numpy(), signal.reindex(bars.index).fillna(0).to_numpy()
    trades, i, n = [], 0, len(bars)
    while i < n:
        if sig[i] != 0 and i + 1 + hold < n:
            entry, exit_ = i + 1, i + 1 + hold
            gross = sig[i] * (opens[exit_] / opens[entry] - 1) * 1e4
            trades.append((bars.index[entry], bars.index[exit_], int(sig[i]),
                           opens[entry], opens[exit_], gross, gross - COST_BPS))
            i = exit_ - 1       # next possible signal: the bar that closes at the exit
            continue
        i += 1
    return pd.DataFrame(trades, columns=["entry_time", "exit_time", "side", "entry",
                                         "exit", "gross_bps", "net_bps"])


def summarise(trades):
    if trades.empty:
        return dict(trades=0, gross_bps=np.nan, net_bps=np.nan, win_rate=np.nan, t_gross=np.nan)
    g = trades["gross_bps"]
    return dict(trades=len(trades), long_share=(trades["side"] > 0).mean(),
                gross_bps=g.mean(), net_bps=trades["net_bps"].mean(),
                win_rate=(trades["net_bps"] > 0).mean(),
                t_gross=g.mean() / (g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 2 else np.nan)


def random_entry_pvalue(bars, trades, hold, seed=7):
    """Share of random-entry runs (same sides, same holding time) with a higher gross mean.

    Keeping the sides fixed removes the effect of simply being short in a falling market.
    """
    if trades.empty:
        return np.nan
    rng = np.random.default_rng(seed)
    o = bars["open"].to_numpy()
    fwd = (o[hold:] / o[:-hold] - 1) * 1e4
    idx = rng.integers(0, len(fwd), size=(N_RANDOM, len(trades)))
    sims = (fwd[idx] * trades["side"].to_numpy()).mean(axis=1)
    return float((sims >= trades["gross_bps"].mean()).mean())


def information_coefficients(bars):
    """Spearman correlation between features and forward returns."""
    rows = []
    o = bars["open"]
    for hold in HOLDS:
        fwd = o.shift(-1 - hold) / o.shift(-1) - 1
        for name, x in {"delta_ratio": bars["delta_ratio"],
                        "cvd_change_1h": bars["cvd"].diff(12) / bars["volume"].rolling(12).sum(),
                        "distance_to_vwap": bars["close"] / bars["vwap"] - 1}.items():
            for part, m in {"in-sample": bars.index < SPLIT, "out-of-sample": bars.index >= SPLIT}.items():
                d = pd.concat([x, fwd], axis=1)[m].dropna()
                rows.append(dict(feature=name, horizon_min=hold * BAR_MINUTES, sample=part,
                                 ic=d.iloc[:, 0].rank().corr(d.iloc[:, 1].rank()), n=len(d)))
    return pd.DataFrame(rows)


def main():
    paths = sorted((ROOT / "data").glob("BTCUSDT-aggTrades-*.zip"))
    raw_bars, raw_fp, quality = of.load_days(paths)
    bars, fp = of.resample(raw_bars, raw_fp, BAR_MINUTES)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    quality.to_csv(out / "data_quality.csv", index=False)
    bars.to_pickle(ROOT / "data" / "bars.pkl")
    fp.to_pickle(ROOT / "data" / "footprint.pkl")

    minutes = np.arange(raw_bars.index.min(), raw_bars.index.max() + 1)
    print(quality.to_string())
    print("missing minutes:", len(minutes) - len(raw_bars), "| 5-min bars:", len(bars))

    information_coefficients(bars).to_csv(out / "information_coefficients.csv", index=False)

    stacked = of.stacked_imbalance(fp)
    ins, oos = bars[bars.index < SPLIT], bars[bars.index >= SPLIT]
    makers = {"cvd_divergence": cvd_divergence, "delta_momentum": delta_momentum}
    grid = []
    for name, lb, hold in itertools.product([*makers, "stacked_imbalance"], LOOKBACKS, HOLDS):
        if name == "stacked_imbalance":
            if lb != LOOKBACKS[0]:
                continue            # no lookback parameter
            sig, lb = stacked, 0
        else:
            sig = makers[name](bars, lb)
        for sample, part in (("in-sample", ins), ("out-of-sample", oos)):
            tr = backtest(part, sig, hold)
            grid.append(dict(signal=name, lookback=lb, hold=hold, sample=sample, **summarise(tr)))
    grid = pd.DataFrame(grid)
    grid.to_csv(out / "parameter_grid.csv", index=False)

    # Choose parameters on in-sample net result only, then look at out-of-sample once.
    final, all_trades = [], []
    for name, g in grid[grid["sample"] == "in-sample"].groupby("signal", sort=False):
        best = g.loc[g["net_bps"].idxmax()]
        lb, hold = int(best["lookback"]), int(best["hold"])
        sig = stacked if name == "stacked_imbalance" else makers[name](bars, lb)
        for sample, part in (("in-sample", ins), ("out-of-sample", oos)):
            tr = backtest(part, sig, hold)
            final.append(dict(signal=name, lookback=lb, hold=hold, sample=sample, **summarise(tr),
                              p_random=random_entry_pvalue(part, tr, hold)))
            all_trades.append(tr.assign(signal=name, sample=sample))
    final = pd.DataFrame(final)
    final.to_csv(out / "selected_results.csv", index=False)
    pd.concat(all_trades).to_csv(out / "trades.csv", index=False)
    print(grid.round(3).to_string())
    print(final.round(3).to_string())


if __name__ == "__main__":
    main()
