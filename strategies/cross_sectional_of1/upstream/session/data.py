"""Build date-major, point-in-time histories and separately stored realised close-to-close legs."""
import hashlib
import json
import sys
import warnings
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parent
ARCH=Path(__file__).resolve().parents[1]/"market"
sys.path.insert(0,str(ARCH))
import market_data as md
SPEC=json.loads((ROOT/"protocol.json").read_text())
warnings.filterwarnings("ignore",category=RuntimeWarning)

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

def normalized(v):
    v=np.asarray(v)
    out=np.zeros(v.shape,dtype=np.float32)
    use=np.isfinite(v)
    if use.sum()>1:
        r=rankdata(v[use])
        out[use]=(r-r.mean())/max(r.std(),1e-8)
    return out

def period(dates,lo,hi):
    return np.flatnonzero((dates[:-2]>=np.datetime64(f"{lo}-01-01"))&(dates[2:]<=np.datetime64(f"{hi}-12-31")))

def prepare(w):
    panel,exposure,_=md.layout(w)
    out=ROOT/"panels"/w
    out.mkdir(parents=True,exist_ok=True)
    with np.load(exposure/"cache/index.npz") as z:
        dates,ids,off=(z[k] for k in ("dates","stock","offsets"))
    stocks=np.load(panel/"tickers.npy")
    inputs=np.load(panel/"features.npy",mmap_mode="r")
    membership=np.load(panel/"csi300.npy",mmap_mode="r")
    price=np.load(ARCH/f"features/{w}/price.npy",mmap_mode="r")
    calendar=np.loadtxt(md.PROVIDER/"calendars/day.txt",dtype="datetime64[D]")
    ix=np.searchsorted(calendar,dates)
    np.testing.assert_array_equal(calendar[ix],dates)
    lo=max(0,ix[0]-125)
    hi=ix[-1]+1
    fields={k:md.read_field(k,stocks,lo,hi) for k in ("open","high","low","close","vwap","volume","amount")}
    for v in fields.values():
        v[v<=0]=np.nan
    o,h,l,c,v,vol,amt=(np.log(fields[k]) for k in ("open","high","low","close","vwap","volume","amount"))
    prev=np.vstack([np.full_like(c[:1],np.nan),c[:-1]])
    streams=dict(gap=o-prev,day=c-o,open_vwap=v-o,late=c-v,upper=h-np.maximum(c,o),
                 lower=np.minimum(c,o)-l,spread=h-l,ret=c-prev)
    streams["volume"]=np.vstack([np.full_like(vol[:1],np.nan),np.diff(vol,axis=0)])
    streams["amount"]=np.vstack([np.full_like(amt[:1],np.nan),np.diff(amt,axis=0)])
    names=[f"orig_{i}" for i in range(20)]+list(md.EXTRA)+["csi300"]
    path_names=[f"{k}_{a}_{b}" for k in streams for a,b in ((0,0),(1,1),(2,4),(5,9),(10,19),(20,59),(60,119))]
    extra_names=["close_to_high20","close_to_low20","volatility60","maxret5","minret5","upcount20",
                 "downcount20","vol_weight5","vol_weight20","gap_day_corr20","vwap_close_vol20","liquidity_change",
                 "market_beta20","market_resid5","market_resid20"]
    names+=path_names+extra_names
    x=np.lib.format.open_memmap(out/"x.npy",mode="w+",dtype="f2",shape=(len(ids),len(names)))
    raw=np.lib.format.open_memmap(out/"legs.npy",mode="w+",dtype="f4",shape=(len(ids),3))
    raw[:]=np.nan
    group=np.zeros(len(ids),dtype=bool)
    labels=np.load(panel/"label.npy",mmap_mode="r") if w!="confirm" else None
    trade=np.load(panel/"trade.npy",mmap_mode="r") if labels is None else None
    ret=streams["ret"]
    market=np.full(len(c),np.nan,dtype="f4")
    state=np.zeros((len(dates),12),dtype="f4")
    for d in np.where(np.diff(off)>0)[0]:
        j=ix[d]-lo
        sl=slice(off[d],off[d+1])
        st=ids[sl]
        market[j]=np.nanmean(ret[j,st])
        gm=streams["gap"][j,st]
        it=streams["day"][j,st]
        # Current and past close observations only.
        now=np.array([np.nanmean(gm),np.nanstd(gm),np.nanmean(it),np.nanstd(it),np.nanmean(streams["spread"][j,st]),
                      np.nanmean(ret[j,st]>0),np.nanmean(ret[j,st]>.09),np.nanmean(ret[j,st]<-.09),
                      np.nanmean(market[j-4:j+1]),np.nanstd(market[j-19:j+1]),
                      np.nanmean(streams["volume"][j,st]),np.nanstd(streams["volume"][j,st])])
        state[d]=np.nan_to_num(now)*np.array([30,30,30,30,30,1,10,10,30,30,1,1])
        path=[]
        for a in streams.values():
            for f,b in ((0,0),(1,1),(2,4),(5,9),(10,19),(20,59),(60,119)):
                result=np.nanmean(a[max(0,j-b):j-f+1],axis=0)
                path.append(normalized(result[st]))
        start=max(0,j-19)
        rr=ret[start:j+1]
        m=market[start:j+1,None]
        beta=np.nanmean((rr-np.nanmean(rr,0))*(m-np.nanmean(m)),0)/(np.nanvar(m)+1e-6)
        residual=rr-beta*m
        weights=vol[start:j+1]-np.nanmax(vol[start:j+1],axis=0)
        weights=np.exp(weights)
        def vw(n):
            return np.nansum(rr[-n:]*weights[-n:],axis=0)/np.maximum(np.nansum(weights[-n:],axis=0),1e-6)
        def correlation(a,b):
            return np.nanmean((a-np.nanmean(a,0))*(b-np.nanmean(b,0)),0)/(np.nanstd(a,0)*np.nanstd(b,0)+1e-8)
        additional=[c[j]-np.nanmax(h[start:j+1],0),c[j]-np.nanmin(l[start:j+1],0),np.nanstd(ret[max(0,j-59):j+1],0),
            np.nanmax(rr[-5:],0),np.nanmin(rr[-5:],0),np.mean(rr>.09,0),np.mean(rr<-.09,0),vw(5),vw(20),
            correlation(streams["gap"][start:j+1],streams["day"][start:j+1]),
            correlation(streams["late"][start:j+1],vol[start:j+1]),np.nanmean(amt[j-4:j+1],0)-np.nanmean(amt[start:j+1],0),
            beta,np.nanmean(residual[-5:],0),np.nanmean(residual,0)]
        group[sl]=membership[st,d]
        x[sl]=np.column_stack([md.date_rank(inputs[st,d]),price[sl],group[sl],*path,
                              *[normalized(a[st]) for a in additional]])
        if d+2<len(dates):
            ok=(trade[st,d+1]&trade[st,d+2]) if labels is None else np.isfinite(labels[st,d])
            total=fields["close"][j+2,st]/fields["close"][j+1,st]-1
            gap=streams["gap"][j+2,st]
            day=streams["day"][j+2,st]
            if labels is not None:
                ref=labels[st,d]
                assert np.isfinite(total[ok]).all()
                np.testing.assert_allclose(ref[ok],total[ok],atol=2e-6)
                total=ref
            ok=ok & np.isfinite(total)&np.isfinite(gap)&np.isfinite(day)
            raw[sl][ok]=np.column_stack([total[ok],gap[ok],day[ok]])
    x.flush()
    raw.flush()
    np.save(out/"market.npy",state)
    np.savez(out/"index.npz",dates=dates,stock=ids,offsets=off,member=group,tickers=stocks)
    (out/"ready.json").write_text(json.dumps(dict(w=w,width=len(names),rows=len(ids),names=names,index=digest(out/"index.npz"),
        src=digest(Path(__file__)),original_index=digest(exposure/"cache/index.npz"))))
    print(w,len(ids),len(names),flush=True)

if __name__=="__main__":
    prepare(sys.argv[1])
