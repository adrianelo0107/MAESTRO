"""Reconstruct the full 2026 market graph with the same minute inputs as strategy 1."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
GRU=ROOT.parent/"cross_sectional_gru"
sys.path.insert(0,str(GRU))
from quarterly_panel import raw_daily
from minute_oos import coverage, qlib_field
from windows import CFG


def prepare(qlib):
    dates, _, _ = coverage()
    with np.load(GRU/"artifacts/quarterly/full.npz",allow_pickle=False) as data:
        stocks=data["stocks"]
    raw=np.stack([raw_daily(day).reindex(stocks)[CFG["features"]].to_numpy(dtype=float) for day in dates])
    cal=pd.Index((qlib/"calendars/day.txt").read_text().splitlines())
    for j,s in enumerate(stocks):
        live=raw[:,j,4]>0
        if not live.any():
            continue
        market=("sh" if s.startswith("6") else "sz")+s
        factor=qlib_field(qlib,cal,market,"factor",dates)
        if not (np.isfinite(factor[live]) & (factor[live]>0)).all():
            raise ValueError(f"Missing adjustment factor for {s}")
        raw[:,j,:4]*=factor[:,None]
        raw[:,j,4]/=factor
    bars=raw.astype(np.float32)
    with np.load(GRU/"artifacts/quarterly/minute_scoring.npz",allow_pickle=False) as ref:
        np.testing.assert_array_equal(ref["dates"],dates)
        ids=pd.Index(stocks).get_indexer(ref["stocks"])
        if min(ids)<0: raise ValueError("Missing CSI 300 symbol")
        selected=bars[:,ids]
        base=ref["bars"]
        a=(np.isfinite(selected)&(selected>0)).all(2)
        b=(np.isfinite(base)&(base>0)).all(2)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_array_equal(selected[a],base[b])
    dest=ROOT/"artifacts/minute_all.npz"
    dest.parent.mkdir(exist_ok=True)
    tmp=dest.with_name("minute_all.tmp.npz")
    np.savez_compressed(tmp,dates=dates.to_numpy(dtype=str),stocks=stocks,bars=bars)
    tmp.replace(dest)
    print("All-market daily graph from minutes:",bars.shape,"matched CSI 300 bars:",a.sum())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("qlib",type=Path)
    prepare(p.parse_args().qlib)
