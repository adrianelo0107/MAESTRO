"""Point-in-time characteristic panel from the Qlib daily bin provider."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
HOME=Path.home()
PROVIDER=Path(os.environ.get("CUFEL_OF1_PROVIDER", HOME/"quant_shared/data/qlib/cn_data"))
PAPER=HOME/"FactorVAE_main_20261123"
LATE=HOME/"FactorVAE_rank_period_2025"
PLAN=json.loads((HERE/"design.json").read_text())
EXTRA = ["ret1","ret3","ret5","ret10","ret20","ret60","gap","intraday","gap5","intraday5",
         "gap20","intraday20","close_to_vwap","vwap5","vwap20","close_location","location5",
         "range","range5","vol5","vol20","volume_shock","volume5_20","amount","illiquid20",
         "max20","min20","vol_up_down","gap_intraday","reversal_volume","vwap_volume"]

def layout(window):
    if window=="paper":
        return PAPER/"panel", HOME/"FactorVAE_exposure_transition_20261123", HOME/"FactorVAE_joint_exposure_20261123"
    if window=="late":
        return LATE/"base/panel", LATE/"exposure", LATE/"rank"
    return HERE/"confirm/panel",HERE/"confirm/exposure",LATE/"rank"

def date_rank(a):
    a=np.asarray(a)
    one=a.ndim==1
    if one: a=a[:,None]
    out=np.zeros(a.shape,dtype="f4")
    for j,col in enumerate(a.T):
        ok=np.isfinite(col)
        if ok.sum()>1:
            r=rankdata(col[ok])
            sd=r.std()
            if sd>1e-6: out[ok,j]=(r-r.mean())/sd
    return out[:,0] if one else out

def read_field(field,tickers,lo,hi):
    arr=np.full((hi-lo,len(tickers)),np.nan,dtype="f4")
    for j,t in enumerate(tickers):
        path=PROVIDER/"features"/str(t).lower()/(field+".day.bin")
        if not path.exists(): continue
        with path.open("rb") as stream:
            start=int(np.fromfile(stream,dtype="<f4",count=1)[0])
            stop=start+path.stat().st_size//4-1
            a,b=max(start,lo),min(stop,hi)
            if a<b:
                stream.seek(4*(1+a-start))
                arr[a-lo:b-lo,j]=np.fromfile(stream,dtype="<f4",count=b-a)
    return arr

def generate(window):
    panel,exp,_=layout(window)
    with np.load(exp/"cache/index.npz") as f:
        dates,offset,stock=(f[k] for k in ["dates","offsets","stock"])
    tickers=np.load(panel/"tickers.npy")
    cal=np.loadtxt(PROVIDER/"calendars/day.txt",dtype="datetime64[D]")
    ix=np.searchsorted(cal,dates)
    np.testing.assert_array_equal(cal[ix],dates)
    lo=max(0,ix[0]-70)
    hi=ix[-1]+1
    fields={f:read_field(f,tickers,lo,hi) for f in ["close","open","high","low","vwap","volume","amount"]}
    for a in fields.values(): a[a<=0]=np.nan
    c,o,h,l,vwap,v,amt=(fields[f] for f in ["close","open","high","low","vwap","volume","amount"])
    # Reconciliation against the independent archived labels is performed on train dates only.
    np.seterr(divide="ignore",invalid="ignore")
    rr=np.full_like(c,np.nan)
    rr[1:]=np.log(c[1:]/c[:-1])
    gap=np.full_like(c,np.nan)
    gap[1:]=np.log(o[1:]/c[:-1])
    intr=np.log(c/o)
    vw=np.log(c/vwap)
    loc=np.where(h>l,2*(c-l)/(h-l)-1,0.)
    span=np.log(h/l)
    logvol=np.log(v)
    logamt=np.log(amt)
    out=HERE/"features"/window
    out.mkdir(parents=True,exist_ok=True)
    path=out/"price.npy"
    dest=np.lib.format.open_memmap(path,"w+",dtype="f4",shape=(offset[-1],len(EXTRA)))
    train_check = np.load(panel/"label.npy",mmap_mode="r") if window!="confirm" else None
    last_train = PLAN["windows"][window]["train"][1] if window!="confirm" else 0
    check_count=0
    for d in np.where(np.diff(offset)>0)[0]:
        t=ix[d]-lo
        sl=slice(offset[d],offset[d+1])
        ids=stock[sl]
        def mean(z,n): return np.nanmean(z[t+1-n:t+1],axis=0)
        def std(z,n): return np.nanstd(z[t+1-n:t+1],axis=0)
        prev = [np.log(c[t]/c[t-k]) for k in [1,3,5,10,20,60]]
        up = np.nanmean(np.maximum(rr[t-19:t+1],0)**2,axis=0)
        down = np.nanmean(np.minimum(rr[t-19:t+1],0)**2,axis=0)
        raw = [*prev,gap[t],intr[t],mean(gap,5),mean(intr,5),mean(gap,20),mean(intr,20),
               vw[t],mean(vw,5),mean(vw,20),loc[t],mean(loc,5),span[t],mean(span,5),
               std(rr,5),std(rr,20),logvol[t]-mean(logvol,20),mean(logvol,5)-mean(logvol,20),
               logamt[t],np.nanmean(np.abs(rr[t-19:t+1])/amt[t-19:t+1],axis=0)]
        raw.extend([np.nanmax(rr[t-19:t+1],axis=0),np.nanmin(rr[t-19:t+1],axis=0),
                    (up-down)/(up+down+1e-12)])
        ranks=date_rank(np.stack(raw,axis=1)[ids])
        interactions=np.column_stack([ranks[:,6]*ranks[:,7],ranks[:,0]*ranks[:,21],ranks[:,12]*ranks[:,21]])
        dest[sl]=np.column_stack([ranks,interactions])
        if train_check is not None and int(str(dates[d])[:4])<=last_train and d%127==0 and t+2<len(c):
            future=c[t+2,ids]/c[t+1,ids]-1
            yr=train_check[ids,d]
            ok=np.isfinite(yr)&np.isfinite(future)
            assert ok.any()
            np.testing.assert_allclose(yr[ok],future[ok],rtol=1e-5,atol=2e-6)
            check_count+=int(ok.sum())
    dest.flush()
    (out/"done.json").write_text(json.dumps(dict(fields=EXTRA,rows=int(offset[-1]),train_price_checks=check_count)))
    print(window,len(tickers),int(offset[-1]),check_count,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("window",choices=["paper","late","confirm"])
    generate(p.parse_args().window)
