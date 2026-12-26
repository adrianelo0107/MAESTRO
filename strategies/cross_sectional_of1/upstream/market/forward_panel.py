"""Build live-compatible 2026 inputs using the 2015-22 normalization and frozen networks."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from market_data import HERE, LATE, PROVIDER, generate, layout

sys.path.insert(0,str(LATE/"base/code"))
from prepare import membership, intervals

FIRST="2023-07-03"
LAST="2026-11-12"

def reference_days(dates):
    return np.flatnonzero((dates>=np.datetime64("2024-02-01")) &
                          (dates<=np.datetime64("2024-12-31")))[::20]

def prepare():
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D
    out,exp,_=layout("confirm")
    out.mkdir(parents=True,exist_ok=True)
    qlib.init(provider_uri=str(PROVIDER),region=REG_CN,kernels=2,expression_cache=None,dataset_cache=None)
    old=LATE/"base/panel"
    manifest=json.loads((old/"manifest.json").read_text())
    dates=np.array(D.calendar(start_time=FIRST,end_time=LAST),dtype="datetime64[D]")
    all_a=intervals(PROVIDER,"all")
    all_a=all_a[all_a.ticker.str.fullmatch(r"SH(?:60[0135]|68[89])\d{3}|SZ(?:00[0123]|30[01])\d{3}")]
    all_a=all_a[(all_a.start<=LAST)&(all_a.end>=FIRST)]
    stocks=np.array(sorted(all_a.ticker.unique()))
    members=membership(all_a,stocks,dates)
    idx=membership(intervals(PROVIDER,"csi300"),stocks,dates)
    dates_pd=pd.DatetimeIndex(dates)
    stats=np.asarray(manifest["center_scale"])
    arr=np.lib.format.open_memmap(out/"features.npy","w+",dtype="f4",shape=(*members.shape,20))
    traded=np.zeros_like(members)
    for j in range(0,len(stocks),96):
        names=stocks[j:j+96].tolist()
        df=D.features(names,manifest["expressions"],start_time=str(dates[0]),end_time=str(dates[-1]))
        df=df.reindex(pd.MultiIndex.from_product([names,dates_pd],names=["instrument","datetime"]))
        dat=df.to_numpy(dtype="f4").reshape(len(names),len(dates),-1)
        raw=dat[:,:,:20].copy()
        for col,(center,scale) in enumerate(stats):
            v=raw[:,:,col]
            v[:]=np.where(np.isfinite(v),np.clip((v-float(center))/float(scale),-3,3),0.)
        arr[j:j+len(names)]=raw
        traded[j:j+len(names)]=members[j:j+len(names)]&(dat[:,:,20]>0)&(dat[:,:,21]>0)&np.isfinite(dat[:,:,20:]).all(2)
    arr.flush()
    counts=np.pad(traded.cumsum(1,dtype="i4"),((0,0),(1,0)))
    eligible=np.zeros_like(members)
    eligible[:,19:]=(counts[:,20:]-counts[:,:-20])==20
    for name,v in [("calendar",dates),("tickers",stocks),("eligible",eligible),("trade",traded),("csi300",idx)]:
        np.save(out/(name+".npy"),v)
    old_days=np.load(old/"calendar.npy")
    old_stocks=np.load(old/"tickers.npy")
    ii,jj=np.intersect1d(stocks,old_stocks,return_indices=True)[1:]
    old_eligible=np.load(old/"eligible.npy",mmap_mode="r")
    old_features=np.load(old/"features.npy",mmap_mode="r")
    max_error=0.
    for d in reference_days(dates):
        od=np.searchsorted(old_days,dates[d])
        np.testing.assert_array_equal(stocks[np.flatnonzero(eligible[:,d])],old_stocks[np.flatnonzero(old_eligible[:,od])])
        k=eligible[ii,d]
        err=np.max(np.abs(arr[ii[k],d]-old_features[jj[k],od]))
        max_error=max(max_error,float(err))
    assert max_error<2e-5,max_error
    first=np.searchsorted(dates,np.datetime64("2023-08-15"))
    ids=[np.flatnonzero(eligible[:,d]) if d>=first else np.empty(0,dtype=int) for d in range(len(dates))]
    off=np.r_[0,np.cumsum([len(i) for i in ids])]
    dest=exp/"cache"
    dest.mkdir(parents=True,exist_ok=True)
    np.savez(dest/"index.npz",dates=dates,stock=np.concatenate(ids).astype("i4"),offsets=off)
    (out/"ready.json").write_text(json.dumps(dict(overlap_feature_max=max_error,source=str(PROVIDER),
        last=str(dates[-1]),rows=int(off[-1]),tickers=len(stocks),center_scale=stats.tolist()),indent=2))
    print("History extension prepared",len(stocks),max_error,flush=True)

@torch.inference_mode()
def cache(seed):
    from model import FactorVAE
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    panel,exp,_=layout("confirm")
    with np.load(exp/"cache/index.npz") as z:
        dates,off,stocks=(z[k] for k in ["dates","offsets","stock"])
    feats=torch.from_numpy(np.load(panel/"features.npy")).cuda()
    pt=torch.load(LATE/f"base/runs/{seed}/best.pt",weights_only=True,map_location="cuda")
    model=FactorVAE(**pt["config"]["model"]).cuda().eval()
    model.load_state_dict(pt["weights"])
    out=exp/f"cache/{seed}"
    out.mkdir(exist_ok=True)
    raw=np.lib.format.open_memmap(out/"x.npy","w+",dtype="f4",shape=(off[-1],78))
    base=np.empty(off[-1],dtype="f4")
    market=np.full((len(dates),16),np.nan,dtype="f4")
    grid=np.full((len(dates),feats.shape[0]),-1,dtype="i4")
    past=torch.arange(-19,1,device="cuda")
    for d in np.where(np.diff(off)>0)[0]:
        sl=slice(off[d],off[d+1])
        ids=stocks[sl]
        grid[d,ids]=np.arange(off[d],off[d+1])
        x=feats[torch.as_tensor(ids.astype("i8"),device="cuda")[:,None],(d+past)[None,:]][None]
        e=model.encode_history(x)
        m=model.prior(e,torch.ones(e.shape[:2],device="cuda",dtype=torch.bool))
        ex=model.exposures(e)
        mu,_=model.decode(ex,m)
        base[sl]=mu[0].cpu().numpy()/100
        market[d]=torch.cat(m,dim=1)[0].cpu().numpy()
        buf=raw[sl]
        buf[:,:8]=ex[2][0].cpu().numpy()
        buf[:,26:58]=e[0].cpu().numpy()
        buf[:,58:]=x[0,:,-1].cpu().numpy()
        for lag,col,flag in [(1,8,24),(5,16,25)]:
            other=grid[d-lag,ids]
            ok=other>=0
            buf[:,col:col+8]=0.
            buf[ok,col:col+8]=buf[ok,:8]-raw[other[ok],:8]
            buf[:,flag]=ok
    raw.flush()
    np.save(out/"base.npy",base)
    np.save(out/"market.npy",market)
    old=LATE/"exposure/cache"
    with np.load(old/"index.npz") as idx:
        old_dates,old_off=idx["dates"],idx["offsets"]
    old_base=np.load(old/f"{seed}/base.npy",mmap_mode="r")
    old_x=np.load(old/f"{seed}/x.npy",mmap_mode="r")
    errors=[0.,0.]
    for d in reference_days(dates):
        j=np.searchsorted(old_dates,dates[d])
        s=slice(off[d],off[d+1])
        os=slice(old_off[j],old_off[j+1])
        errors=[max(errors[0],float(np.abs(base[s]-old_base[os]).max())),
                max(errors[1],float(np.abs(raw[s]-old_x[os]).max()))]
    assert errors[0]<2e-5 and errors[1]<.01,errors
    (out/"ready.json").write_text(json.dumps(dict(seed=seed,overlap_error=errors)))
    print("Frozen teacher extension",seed,errors,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["panel","cache","price"])
    p.add_argument("--seed",type=int)
    a=p.parse_args()
    if a.stage=="panel": prepare()
    elif a.stage=="cache": cache(a.seed)
    else: generate("confirm")
