"""
Module:       test_orderflow.py
Project:      BTC Order Flow Research
Description:  Small hand-checked cases for the feature and backtest code.
Author:       Sun Xue
Created:      2026-12-25
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import orderflow as of
import research as rs


def trades():
    return pd.DataFrame({
        "price": [100.0, 111.0, 109.0, 120.0], "quantity": [1.0, 2.0, 3.0, 4.0],
        "transact_time": [0, 1_000, 59_999, 60_000],
        "is_buyer_maker": [False, True, False, True]})


def test_aggressor_side_and_bars():
    bars, fp = of.aggregate_chunk(trades())
    assert bars.loc[0, ["open", "high", "low", "close"]].tolist() == [100, 111, 100, 109]
    assert (bars.loc[0, "buy"], bars.loc[0, "sell"]) == (4.0, 2.0)
    assert (bars.loc[1, "buy"], bars.loc[1, "sell"]) == (0.0, 4.0)
    assert fp.loc[(0, 100.0), "buy"] == 4.0 and fp.loc[(0, 110.0), "sell"] == 2.0


def test_chunk_split_gives_same_result():
    t = trades()
    whole, _ = of.aggregate_chunk(t)
    parts = of.merge_bars([of.aggregate_chunk(t[:2])[0], of.aggregate_chunk(t[2:])[0]])
    pd.testing.assert_frame_equal(whole, parts)


def test_volume_profile():
    idx = pd.MultiIndex.from_tuples([(0, 10.0), (0, 20.0), (0, 30.0)], names=["time", "level"])
    fp = pd.DataFrame({"buy": [1.0, 5.0, 2.0], "sell": [0.0, 5.0, 0.0]}, index=idx)
    _, poc, (low, high) = of.volume_profile(fp)
    assert poc == 20.0 and low <= poc <= high


def _bars(n=60):
    p = np.linspace(100, 110, n)
    idx = pd.date_range("2026-12-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"open": p, "close": p, "delta_ratio": rng.normal(size=n),
                         "cvd": rng.normal(size=n).cumsum()}, index=idx)


def test_entry_is_next_open_and_cost_is_charged():
    b = _bars()
    sig = pd.Series(0, index=b.index)
    sig.iloc[10] = 1
    t = rs.backtest(b, sig, hold=3)
    assert len(t) == 1
    assert t.loc[0, "entry_time"] == b.index[11] and t.loc[0, "exit_time"] == b.index[14]
    assert np.isclose(t.loc[0, "gross_bps"] - t.loc[0, "net_bps"], rs.COST_BPS)


def test_signals_do_not_use_future_data():
    b = _bars()
    changed = b.copy()
    changed.iloc[41:] = changed.iloc[41:] * 3 + 5
    for f in (rs.cvd_divergence, rs.delta_momentum):
        pd.testing.assert_series_equal(f(b, 12).iloc[:41], f(changed, 12).iloc[:41])
