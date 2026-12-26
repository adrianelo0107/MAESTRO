"""Replay observed weekday and price-grid exposures from daily bars and store future entry classes separately."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
from data import md,digest

def rr(v):
    return (rankdata(v)-.5)/len(v)-.5

def make():
    calendar=np.loadtxt(md.PROVIDER/"calendars/day.txt",dtype="datetime64[D]")
    lo,hi=np.searchsorted(calendar,[np.datetime64("2006-01-01"),np.datetime64("2026-11-13")])
    dates=calendar[lo:hi]
    listing=pd.read_csv(md.PROVIDER/"instruments/all.txt",sep="\t",header=None,names=["ticker","start","end"],dtype=str)
    listing=listing[listing.ticker.str.fullmatch(r"SH(?:60[0135]|68[89])\d{3}|SZ(?:00[0123]|30[01])\d{3}")]
    stocks=np.asarray(sorted(listing.ticker.unique()))
    ix={s:i for i,s in enumerate(stocks)}
    n=len(stocks)
    member=np.zeros((len(dates),n),dtype=bool)
    for row in listing.itertuples():
        a,b=np.searchsorted(dates,[np.datetime64(row.start),np.datetime64(row.end)+1])
        member[a:b,ix[row.ticker]]=True
    c,o,h,l,v,f,amount=[md.read_field(k,stocks,lo,hi) for k in ("close","open","high","low","volume","factor","amount")]
    trade=member&(v>0)&(c>0)&(o>0)&(h>0)&(l>0)
    pre=np.vstack([np.zeros((1,n),dtype="i4"),trade.cumsum(0,dtype="i4")])
    elig=np.zeros_like(trade)
    elig[19:]=pre[20:]-pre[:-20]==20
    daystate=np.full((len(dates),n),9,dtype="i1")
    # Different half-lives for the stock's weekday-conditioned holding return, gap and session.
    weeks=(42,126,378)
    week=np.zeros((3,5,n,4),dtype="f4")
    wc=np.zeros((3,5,n),dtype="f4")
    events=("up_extreme","down_extreme","at_high","at_low","flat","gap_zero","body_zero",
            "body_reversal","range_ticks","close_vwap","turnover_up","turnover_down","gap_share","wick")
    hist=np.zeros((3,n,len(events)),dtype="f4")
    mass=np.zeros((3,n),dtype="f4")
    # Stable but stock-specific distribution of entry paths, including recent conditional persistence.
    counts=np.zeros((n,9),dtype="f4")
    transition=np.zeros((n,9,9),dtype="f4")
    previous=np.full(n,9,dtype="i1")
    names=[f"week_{k}_{j}" for k in weeks for j in ("rank","gap","body","abs_rank")]
    names+=["week_short_vs_all","week_long_vs_all","week_long_vs_last","same_week_asym"]
    names += [f"{s}_{m}" for m in (5,21,126) for s in events]+["size_of_tick","current_range_ticks","price_vs60_high","price_vs252_high",
                  "price_vs252_low","return120","return252","vol_ratio20_120","amount_ratio5_120","range_over_price",
                  "turnover_weighted60","reversal_vs_price","week_signal_vs_risk"]
    outputs={}
    for w in ("confirm",):
        orig=BASE/f"panels/{w}"
        with np.load(orig/"index.npz") as z:
            ds,st,off,ticks=(z[k] for k in ("dates","stock","offsets","tickers"))
        dest=HERE/f"panels/{w}";dest.mkdir(exist_ok=True,parents=True)
        def array(name,shape,typ):
            return np.lib.format.open_memmap(dest/(name+".npy"),"w+",dtype=typ,shape=shape)
        outputs[w]=(ds,st,off,np.array([ix[t] for t in ticks]),dest,
                    array("exposure",(len(st),len(names)),"f2"),array("path_prior",(len(st),9),"f2"),
                    array("entry",(len(st),),"i1"))
    dec=np.exp(-np.log(2)/np.asarray((5,21,126),dtype="f4"))
    wd=np.exp(-np.log(2)/np.array(weeks,dtype="f4"))
    for t in range(20,len(dates)):
        take=elig[t-1]&trade[t]
        ids=np.flatnonzero(take)
        if len(ids)<60:
            previous[:]=9
            continue
        rt=c[t,ids]/c[t-1,ids]-1
        gap=o[t,ids]/c[t-1,ids]-1
        day=c[t,ids]/o[t,ids]-1
        rg,gg,bd=map(rr,(rt,gap,day))
        cat=np.clip(((gg+.5)*3).astype(int),0,2)*3+np.clip(((bd+.5)*3).astype(int),0,2)
        daystate[t,ids]=cat
        weekday=dates[t].astype(object).weekday()
        week*=wd[:,None,None,None]; wc*=wd[:,None,None]
        week[:,weekday,ids,:]+=np.column_stack([rg,gg,bd,abs(rg)])
        wc[:,weekday,ids]+=1
        tick=c[t,ids]/np.maximum(f[t,ids],1e-10)
        rng=(h[t,ids]-l[t,ids])/np.maximum(f[t,ids],1e-10)*100
        logv=np.log(np.maximum(amount[t,ids],1))
        size=rr(logv)
        signed=rr(abs(rt))
        ev=np.column_stack([rt>.094,rt<-.094,np.isclose(c[t,ids],h[t,ids],rtol=1e-6),
              np.isclose(c[t,ids],l[t,ids],rtol=1e-6),abs(rt)<1e-6,abs(gap)<1e-6,abs(day)<1e-6,
              np.sign(gap)*np.sign(day),np.log1p(rng.clip(0,1e6)),(2*c[t,ids]-h[t,ids]-l[t,ids])/(h[t,ids]-l[t,ids]+1e-6),
              size*(rt>0),size*(rt<0),abs(gap)/(abs(gap)+abs(day)+1e-6),
              (np.minimum(c[t,ids],o[t,ids])-l[t,ids]-(h[t,ids]-np.maximum(c[t,ids],o[t,ids])))/(h[t,ids]-l[t,ids]+1e-6)])
        hist*=dec[:,None,None];mass*=dec[:,None]
        hist[:,ids]+=ev;mass[:,ids]+=1
        counts*=.995;transition*=.995
        counts[ids,cat]+=1
        known=previous[ids]<9
        transition[ids[known],previous[ids[known]],cat[known]]+=1
        previous[:]=9; previous[ids]=cat
        for w,(ds,st,off,mp,dest,xx,pp,parent) in outputs.items():
            j=ds.searchsorted(dates[t])
            if j>=len(ds) or ds[j]!=dates[t] or off[j]==off[j+1]:
                continue
            sl=slice(off[j],off[j+1]); z=mp[st[sl]]
            expect=(weekday+2)%5
            center=week.sum(axis=1)[:,z]/np.maximum(wc.sum(axis=1)[:,z,None],1)
            we=(week[:,expect,z]+9*center)/(wc[:,expect,z,None]+9)
            prior=(counts[z]+4)/(counts[z].sum(1,keepdims=True)+36)
            last=previous[z]
            cnt=transition[z,last.clip(0,8)]
            pp[sl]=np.where((last<9)[:,None],(cnt+18*prior)/(cnt.sum(1,keepdims=True)+18),prior)
            tm=hist[:,z]/np.maximum(mass[:,z,None],1)
            prev60=c[max(0,t-59):t+1,z]
            prev252=c[max(0,t-251):t+1,z]
            price=c[t,z]/np.maximum(f[t,z],1e-10)
            hvol=np.diff(np.log(np.maximum(prev252[-121:],1e-10)),axis=0)
            lvol=amount[max(0,t-119):t+1,z]
            with np.errstate(all="ignore"):
                extra=np.column_stack([1/np.maximum(.01,price),np.log1p(np.maximum(0,(h[t,z]-l[t,z])/np.maximum(f[t,z],1e-9)*100)),
                    c[t,z]/np.nanmax(prev60,0),c[t,z]/np.nanmax(prev252,0),c[t,z]/np.nanmin(prev252,0),
                    c[t,z]/c[max(0,t-120),z],c[t,z]/c[max(0,t-252),z],
                    np.nanstd(hvol[-20:],axis=0)/(1e-5+np.nanstd(hvol,axis=0)),np.nanmean(lvol[-5:],0)/(1+np.nanmean(lvol,0)),
                    (h[t,z]-l[t,z])/c[t,z],np.nansum(hvol[-60:]*lvol[-len(hvol[-60:]):],axis=0)/(1+np.nansum(lvol[-len(hvol[-60:]):],axis=0)),
                    (c[t,z]/c[t-1,z]-1)/np.sqrt(np.maximum(price,.01)),we[-1,:,0]*tm[-1,:,8]])
            feat=np.column_stack([we.transpose(1,0,2).reshape(len(z),-1),we[0,:,0]-center[0,:,0],we[2,:,0]-center[2,:,0],
                                 we[2,:,0]-we[0,:,0],we[2,:,1]-we[2,:,2],tm.transpose(1,0,2).reshape(len(z),-1),extra])
            xx[sl]=md.date_rank(feat)
    # Materialize only supervisor arrays here. Inference opens exposure and path_prior alone.
    for w,(ds,st,off,mp,dest,xx,pp,parent) in outputs.items():
        calendar_ids=np.searchsorted(dates,ds)
        parent[:]=9
        for j in np.flatnonzero(np.diff(off)):
            t=calendar_ids[j]+1
            if t<len(dates): parent[off[j]:off[j+1]]=daystate[t,mp[st[off[j]:off[j+1]]]]
        xx.flush();pp.flush();parent.flush()
        (dest/"ready.json").write_text(json.dumps(dict(source=digest(Path(__file__)),width=len(names),names=names,rows=len(st))))
        print(w,len(st),len(names),flush=True)

if __name__=="__main__":
    make()
