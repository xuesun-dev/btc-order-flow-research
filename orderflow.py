"""
Module:       orderflow.py
Project:      BTC Order Flow Research
Description:  Builds order flow features from tick-by-tick aggregated trades:
              time bars with delta, CVD, session VWAP, footprint and volume profile.
Author:       Sun Xue
Created:      2026-12-25
"""
from pathlib import Path

import numpy as np
import pandas as pd

MINUTE_MS = 60_000
TICK_BUCKET = 10.0      # footprint price bucket, in USD

COLUMNS = ["agg_trade_id", "price", "quantity", "transact_time", "is_buyer_maker"]


def iter_trades(path, chunksize=4_000_000):
    """Yield chunks of one daily Binance aggTrades file."""
    yield from pd.read_csv(path, usecols=COLUMNS, chunksize=chunksize)


def aggregate_chunk(df, bucket=TICK_BUCKET):
    """Reduce raw trades to 1-minute bars and a 1-minute footprint.

    is_buyer_maker == True means the buyer was resting in the book, so the
    aggressor was a SELLER. Otherwise the aggressor was a buyer.
    """
    qty = df["quantity"].to_numpy()
    price = df["price"].to_numpy()
    sell_side = df["is_buyer_maker"].to_numpy(dtype=bool)
    t = pd.DataFrame({
        "minute": df["transact_time"].to_numpy() // MINUTE_MS,
        "level": np.floor(price / bucket) * bucket,
        "price": price,
        "buy": np.where(sell_side, 0.0, qty),
        "sell": np.where(sell_side, qty, 0.0),
        "notional": price * qty,
    })
    bars = t.groupby("minute").agg(
        open=("price", "first"), high=("price", "max"),
        low=("price", "min"), close=("price", "last"),
        buy=("buy", "sum"), sell=("sell", "sum"),
        notional=("notional", "sum"), n_trades=("price", "size"))
    footprint = t.groupby(["minute", "level"])[["buy", "sell"]].sum()
    return bars, footprint


def merge_bars(parts):
    """Merge partial bars (a minute can be split across two chunks)."""
    return pd.concat(parts).groupby(level=0).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last",
         "buy": "sum", "sell": "sum", "notional": "sum", "n_trades": "sum"})


def load_days(paths):
    """Aggregate daily files and collect data-quality statistics."""
    bars, fps, quality = [], [], []
    for path in paths:
        rows = 0
        first_id = last_id = last_ts = None
        id_gaps = time_reversals = 0
        volume = 0.0
        for chunk in iter_trades(path):
            ids = chunk["agg_trade_id"].to_numpy()
            ts = chunk["transact_time"].to_numpy()
            id_gaps += int((np.diff(ids) != 1).sum())
            time_reversals += int((np.diff(ts) < 0).sum())
            if last_id is not None:
                id_gaps += int(ids[0] - last_id != 1)
                time_reversals += int(ts[0] < last_ts)
            first_id = ids[0] if first_id is None else first_id
            last_id, last_ts = ids[-1], ts[-1]
            rows += len(chunk)
            volume += float(chunk["quantity"].sum())
            b, f = aggregate_chunk(chunk)
            bars.append(b)
            fps.append(f)
        quality.append({"file": Path(path).name, "trades": rows, "volume_btc": volume,
                        "first_id": first_id, "last_id": last_id,
                        "id_gaps": id_gaps, "time_reversals": time_reversals})
    bars = merge_bars(bars)
    footprint = pd.concat(fps).groupby(level=[0, 1]).sum()
    return bars, footprint, pd.DataFrame(quality)


def resample(bars, footprint, minutes=5):
    """Roll 1-minute data up to N-minute bars and footprint, and add features."""
    b = bars.groupby(bars.index // minutes).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last",
         "buy": "sum", "sell": "sum", "notional": "sum", "n_trades": "sum"})
    f = footprint.reset_index()
    f["minute"] //= minutes
    f = f.groupby(["minute", "level"])[["buy", "sell"]].sum()

    b.index = pd.to_datetime(b.index * minutes * MINUTE_MS, unit="ms", utc=True)
    b.index.name = "time"
    f = f.reset_index()
    f["time"] = pd.to_datetime(f.pop("minute") * minutes * MINUTE_MS, unit="ms", utc=True)
    f = f.set_index(["time", "level"]).sort_index()

    b["volume"] = b["buy"] + b["sell"]
    b["delta"] = b["buy"] - b["sell"]
    b["delta_ratio"] = b["delta"] / b["volume"]
    b["cvd"] = b["delta"].cumsum()
    day = b.index.floor("D")
    b["vwap"] = b["notional"].groupby(day).cumsum() / b["volume"].groupby(day).cumsum()
    return b, f


def stacked_imbalance(footprint, bucket=TICK_BUCKET, ratio=3.0, stack=3, min_volume=5.0):
    """Per bar: +1 stacked buy imbalance, -1 stacked sell imbalance, 0 none or both.

    Diagonal comparison used on footprint charts: aggressive buys at a level
    against aggressive sells one level below, and the mirror for sells.
    """
    out = {}
    for time, g in footprint.groupby(level="time"):
        g = g.droplevel("time")
        levels = np.arange(g.index.min(), g.index.max() + bucket / 2, bucket)
        g = g.reindex(levels, fill_value=0.0)
        buy, sell = g["buy"].to_numpy(), g["sell"].to_numpy()
        buy_hit = (buy[1:] >= min_volume) & (buy[1:] >= ratio * sell[:-1])
        sell_hit = (sell[:-1] >= min_volume) & (sell[:-1] >= ratio * buy[1:])
        out[time] = int(_has_run(buy_hit, stack)) - int(_has_run(sell_hit, stack))
    return pd.Series(out, name="stacked_imbalance")


def _has_run(flags, length):
    run = 0
    for flag in flags:
        run = run + 1 if flag else 0
        if run >= length:
            return True
    return False


def volume_profile(footprint, value_area=0.70):
    """Return total volume by price, point of control and value area (low, high)."""
    vol = footprint.sum(axis=1).groupby(level="level").sum().sort_index()
    poc_i = int(vol.to_numpy().argmax())
    v = vol.to_numpy()
    lo = hi = poc_i
    covered, target = v[poc_i], value_area * v.sum()
    while covered < target:
        up = v[hi + 1] if hi + 1 < len(v) else -1.0
        down = v[lo - 1] if lo > 0 else -1.0
        if up >= down:
            hi += 1
            covered += up
        else:
            lo -= 1
            covered += down
    return vol, vol.index[poc_i], (vol.index[lo], vol.index[hi])
