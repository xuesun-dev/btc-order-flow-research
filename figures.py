"""
Module:       figures.py
Project:      BTC Order Flow Research
Description:  Draws the project figures from the outputs of research.py.
Author:       Sun Xue
Created:      2026-12-25
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import orderflow as of
from research import COST_BPS, SPLIT

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
BUY, SELL = "#257de0", "#ec4647"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e7e7e7", "#ffffff"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.7, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 12,
    "axes.titleweight": "bold"})


def overview(bars):
    fig, ax = plt.subplots(3, 1, figsize=(11, 8.5), sharex=True, height_ratios=[3, 1.6, 1.3])
    ax[0].plot(bars.index, bars["close"], color=BUY, lw=1.6, label="Price (5-min close)")
    for i, (_, g) in enumerate(bars.groupby(bars.index.floor("D"))):
        ax[0].plot(g.index, g["vwap"], color=INK, lw=1.1, ls=(0, (4, 2)),
                   label="Session VWAP (resets 00:00 UTC)" if i == 0 else None)
    ax[0].set_title("Price and session VWAP, USD")
    ax[0].yaxis.set_major_formatter("{x:,.0f}")
    ax[0].legend(frameon=False, loc="upper right")
    ax[1].plot(bars.index, bars["cvd"] / 1000, color=BUY, lw=1.6)
    ax[1].set_title("Cumulative volume delta, thousand BTC")
    h = bars.resample("1h")["delta"].sum() / 1000
    ax[2].bar(h.index, h, width=0.032, align="edge", color=np.where(h >= 0, BUY, SELL))
    ax[2].set_title("Hourly delta, thousand BTC (blue = net buying, red = net selling)")
    for a in ax:
        a.axvline(SPLIT, color=MUTED, lw=1)
    ax[0].text(SPLIT, ax[0].get_ylim()[0], "  out-of-sample starts", color=MUTED, va="bottom")
    ax[2].xaxis.set_major_locator(mdates.DayLocator())
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.suptitle("BTCUSDT perpetual, 1–7 December 2026", x=0.01, ha="left", fontsize=15, weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "overview.png", dpi=150)
    plt.close(fig)


def footprint_chart(bars, fp, start, n_bars=6):
    window = bars.loc[pd.Timestamp(start, tz="UTC"):].iloc[:n_bars]
    fig, ax = plt.subplots(figsize=(12, 8.5))
    ax.grid(False)
    step = of.TICK_BUCKET
    vmax = max(fp.loc[t].to_numpy().max() for t in window.index)
    for i, (t, bar) in enumerate(window.iterrows()):
        g = fp.loc[t]
        for level, row in g.iterrows():
            for side, x, col in (("sell", i - 0.28, SELL), ("buy", i + 0.08, BUY)):
                v = row[side]
                ax.add_patch(Rectangle((x, level), 0.34, step * 0.92, color=col, lw=0,
                                       alpha=0.06 + 0.54 * v / vmax))
                ax.text(x + 0.17, level + step / 2, f"{v:.0f}", ha="center", va="center", fontsize=8.5)
        # Candle beside the footprint: hollow = close above open, filled = close below open.
        up = bar["close"] >= bar["open"]
        body_low, body_high = sorted((bar["open"], bar["close"]))
        ax.plot([i - 0.37] * 2, [bar["low"], bar["high"]], color=INK, lw=1.2, zorder=2)
        ax.add_patch(Rectangle((i - 0.41, body_low), 0.08, max(body_high - body_low, step * 0.08),
                               facecolor=SURFACE if up else INK, edgecolor=INK, lw=1.2, zorder=3))
        ax.text(i, bars_top(fp, window) + step * 0.7,
                f"{'Up' if up else 'Down'} {bar['close'] - bar['open']:+.0f} USD\ndelta {bar['delta']:+.0f} BTC",
                ha="center", weight="bold")
    ax.set_xlim(-0.6, n_bars - 0.4)
    low = min(fp.loc[t].index.min() for t in window.index)
    ax.set_ylim(low - step * 0.5, bars_top(fp, window) + step * 2.6)
    ax.set_xticks(range(n_bars), [t.strftime("%H:%M") for t in window.index])
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.set_xlabel(f"Bar start, UTC, {window.index[0]:%d %B %Y}")
    ax.set_ylabel("Price, USD")
    ax.set_title("Footprint chart, 5-minute bars\n"
                 "Left (red): BTC sold aggressively.  Right (blue): BTC bought aggressively.  $10 price levels.\n"
                 "Candle: hollow = closed up, filled = closed down.")
    fig.tight_layout()
    fig.savefig(FIG / "footprint.png", dpi=150)
    plt.close(fig)


def bars_top(fp, window):
    return max(fp.loc[t].index.max() for t in window.index) + of.TICK_BUCKET


def profile_chart(fp, day):
    d = fp.loc[pd.Timestamp(day, tz="UTC"):pd.Timestamp(day, tz="UTC") + pd.Timedelta("23h59min")]
    f = d.reset_index()
    f["level"] = f["level"] // 50 * 50
    f = f.groupby(["time", "level"])[["buy", "sell"]].sum()
    vol, poc, (lo, hi) = of.volume_profile(f)
    fig, ax = plt.subplots(figsize=(9, 7))
    inside = (vol.index >= lo) & (vol.index <= hi)
    ax.barh(vol.index + 25, vol, height=42, color=np.where(inside, BUY, "#b7d3f6"))
    ax.text(vol.max() * 1.02, poc + 25, f"Point of control\n{poc:,.0f}–{poc + 50:,.0f}", va="center", weight="bold")
    ax.set_xlim(0, vol.max() * 1.3)
    ax.grid(axis="y", visible=False)
    ax.yaxis.set_major_formatter("{x:,.0f}")
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.set_xlabel("Volume, BTC")
    ax.set_ylabel("Price, USD ($50 levels)")
    ax.set_title(f"Volume profile, {pd.Timestamp(day):%d %B %Y}\n"
                 f"Dark bars: value area {lo:,.0f}–{hi + 50:,.0f}, holding 70% of volume")
    fig.tight_layout()
    fig.savefig(FIG / "volume_profile.png", dpi=150)
    plt.close(fig)


def results_chart(trades):
    names = {"cvd_divergence": "CVD divergence", "delta_momentum": "Delta momentum",
             "stacked_imbalance": "Stacked imbalance"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True, sharex=True)
    for ax, sample in zip(axes, ("in-sample", "out-of-sample")):
        for y, key in enumerate(names):
            x = trades.query("signal == @key and sample == @sample")["net_bps"]
            half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
            ax.errorbar(x.mean(), y, xerr=half, fmt="o", ms=9, color=BUY, lw=2, capsize=4)
            ax.text(x.mean(), y - 0.2, f"{x.mean():+.1f} bps, {len(x)} trades", ha="center",
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
        ax.axvline(0, color=INK, lw=1)
        ax.set_title(sample.capitalize())
        ax.set_xlabel("Average net result per trade, bps")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(3), names.values())
    axes[0].set_ylim(2.5, -0.6)
    fig.suptitle(f"No signal is reliably profitable after {COST_BPS:.0f} bps round-trip cost (bars: 95% interval)",
                 x=0.01, ha="left", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "results.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    bars = pd.read_pickle(ROOT / "data" / "bars.pkl")
    fp = pd.read_pickle(ROOT / "data" / "footprint.pkl")
    FIG.mkdir(exist_ok=True)
    overview(bars)
    footprint_chart(bars, fp, "2026-12-01 10:00")
    profile_chart(fp, "2026-12-07")
    results_chart(pd.read_csv(ROOT / "results" / "trades.csv"))
