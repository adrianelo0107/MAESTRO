"""Prepare historical membership, daily prices, directional limits and dated OF1 rankings."""
from pathlib import Path
import hashlib
import os
import json

import numpy as np
import pandas as pd

from master_scores import members

ROOT=Path(__file__).resolve().parents[2]
DIFFS=Path(os.environ.get("MAESTRO_RESEARCH_ROOT",ROOT/"data"))
Q=Path(os.environ.get("QLIB_CN_DATA",ROOT/"data/qlib/cn_data"))
OUTPUT=ROOT/"out/universe_2024_26"
PATTERN=r"SH6[0-9]{5}|SZ(?:00|30)[0-9]{4}"
OF1_PATTERN=r"SH(?:60[0135]|68[89])[0-9]{3}|SZ(?:00[0123]|30[01])[0-9]{3}"
START,END="2024-01-02","2026-11-12"


def csi300_members(panel):
    calendar = pd.DatetimeIndex(panel["dates"])
    return members(Q/"instruments/csi300.txt", calendar, panel["stocks"]) & panel["all_a"]


def read_series(code,field,lo,hi):
    path=Q/"features"/code.lower()/f"{field}.day.bin"
    arr=np.full(hi-lo,np.nan,np.float32)
    if path.exists():
        data=np.fromfile(path,dtype="<f4")
        origin=int(data[0])
        a,b=max(lo,origin),min(hi,origin+len(data)-1)
        if a<b:
            arr[a-lo:b-lo]=data[a-origin+1:b-origin+1]
    return arr


def prices():
    cal=pd.DatetimeIndex(pd.to_datetime((Q/"calendars/day.txt").read_text().splitlines()))
    lo,hi=cal.searchsorted("2022-11-01"),cal.get_loc(END)+1
    dates=cal[lo:hi]
    listing=pd.read_csv(Q/"instruments/all.txt",sep="\t",names=["code","start","end"])
    stocks=np.array(sorted(listing.loc[listing.code.str.fullmatch(PATTERN)&(listing.end>="2022-11-01")&
                                        (listing.start<=END),"code"].unique()))
    daily={field:np.stack([read_series(s,field,lo,hi) for s in stocks],axis=1)
           for field in ("close","factor","volume","high","low")}
    adj,fac= daily["close"],daily["factor"]
    with np.errstate(divide="ignore",invalid="ignore"):
        raw=np.round(adj/fac,2)
        high,low=[np.round(daily[k]/fac,2) for k in ("high","low")]
    all_a=members(Q/"instruments/all.txt",dates,stocks)
    small=members(Q/"instruments/csi1000.txt",dates,stocks)&all_a
    trade=(daily["volume"]>0)&(raw>0)&np.isfinite(raw)&all_a
    raw[~trade]=np.nan
    adj=np.where(trade,adj,np.nan)
    prev=pd.DataFrame(raw).ffill().shift().to_numpy()
    previous_adj=pd.DataFrame(adj).ffill().shift().to_numpy()
    with np.errstate(divide="ignore",invalid="ignore"):
        reference=np.round(previous_adj/fac,2)
    # RQ price limits and prices are on the same adjusted scale through 2025.
    limit_up=np.full(raw.shape,np.nan,np.float32)
    limit_down=limit_up.copy()
    old=ROOT/"strategies/cross_sectional_gru/artifacts/quarterly/full.npz"
    with np.load(old) as panel:
        di=dates.get_indexer(pd.to_datetime(panel["dates"]))
        si=pd.Index(stocks).get_indexer([("SH" if s.startswith("6") else "SZ")+s for s in panel["stocks"]])
        bars=panel["bars"]
        day=(di>=0)&(panel["dates"]<"2026-01-01")
        ok=si>=0
        loc=np.ix_(di[day],si[ok])
        vals=bars[np.ix_(day,ok)]
        with np.errstate(divide="ignore",invalid="ignore"):
            for out,k in [(limit_up,5),(limit_down,6)]:
                out[loc]=np.round(raw[loc]*(vals[:,:,k]/vals[:,:,3]),2)
    lim_dir=ROOT/"strategies/cross_sectional_factorvae/artifacts/all_a"
    for file in sorted(lim_dir.glob("limits_2026-*.parquet")):
        frame=pd.read_parquet(file)
        ix=dates.get_indexer(pd.to_datetime(frame.trading_date))
        cols=pd.Index(stocks).get_indexer(
            np.where(frame.symbol.str.startswith("6"),"SH","SZ")+frame.symbol)
        valid=(ix>=0)&(cols>=0)
        for arr,k in [(limit_up,"up_limit"),(limit_down,"down_limit")]:
            arr[ix[valid],cols[valid]]=pd.to_numeric(frame.loc[valid,k]).astype("f4")
    has=(limit_up>0)&(limit_down>0)&(limit_up>limit_down)
    buy=trade & np.where(has,raw<limit_up-.004,raw<high-.004)
    sell=trade & np.where(has,raw>limit_down+.004,raw>low+.004)
    benchmarks={}
    for code in ("SH000300","SH000852","SH000985"):
        benchmarks[code]=read_series(code,"close",lo,hi)/read_series(code,"factor",lo,hi)
    pd.DataFrame(benchmarks,index=dates).to_csv(OUTPUT/"indices.csv",index_label="date")
    np.savez(OUTPUT/"daily_panel.npz",dates=dates.strftime("%Y-%m-%d").to_numpy(str),stocks=stocks,
             raw=raw,adj=adj,reference=reference,prev=prev,all_a=all_a,csi1000=small,
             buy=buy,sell=sell,trade=trade,limit_up=limit_up,has=has)


def of1(score_column="of_shared_all", output_path=None):
    source=DIFFS/"FactorVAE/session_factor_vae/opponent_factor"
    listing=pd.read_csv(Q/"instruments/all.txt",sep="\t",names=["code","start","end"])
    listing=listing[listing.code.str.fullmatch(OF1_PATTERN)]
    with np.load(OUTPUT/"daily_panel.npz") as z:
        stocks,dates=z["stocks"],z["dates"]
    codes=pd.Index(stocks)
    assembled={}
    for window,start,end in [("late","2014-11-01","2025-12-31"),("confirm","2025-10-01","2026-11-13")]:
        names=np.array(sorted(listing.loc[(listing.start<=end)&(listing.end>=start),"code"].unique()))
        for seed in range(42,47):
            base=source/f"pred/{window}_{seed}"
            commit=json.loads((base/"commit.json").read_text())
            for file in ("scores","index"):
                with (base/f"{file}.npz").open("rb") as stream:
                    assert hashlib.file_digest(stream,"sha256").hexdigest()==commit[file]
            with np.load(base/"index.npz") as idx:
                day,ids,off=idx["dates"].astype(str),idx["stock"],idx["offsets"]
            with np.load(base/"scores.npz") as z:
                score=z[score_column]
                check=z["of_shared_csi"]
            comparison=pd.read_parquet(ROOT/f"strategies/cross_sectional_of1/results/signals_{seed}.parquet")
            sample=day[len(day)//2]
            i=list(day).index(sample)
            seg=slice(off[i],off[i+1])
            ref=comparison.loc[comparison.date.eq(sample)].set_index("ticker").score
            mapped=pd.Series(check[seg],index=names[ids[seg]]).reindex(ref.index).dropna()
            assert len(mapped)>=.97*len(ref) and mapped.rank().corr(ref.loc[mapped.index].rank())>.995
            assert np.isfinite(score).all()
            for i,d in enumerate(day):
                seg=slice(off[i],off[i+1])
                ranking=codes.get_indexer(names[ids[seg][np.argsort(-score[seg],kind="stable")]])
                assert (ranking>=0).all() and len(np.unique(ranking))==len(ranking)
                assembled[f"{d}_{seed}"]=ranking.astype("i2")
    np.savez(output_path if output_path is not None else OUTPUT/"of1_ranks.npz",**assembled)


if __name__=="__main__":
    OUTPUT.mkdir(parents=True,exist_ok=True)
    prices()
    of1()
