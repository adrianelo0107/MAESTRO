"""Replay observed stock-day ranks; accumulate as-of empirical exposures in four common regimes."""
import json
import re
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
from data import md,digest
warnings.filterwarnings("ignore",category=RuntimeWarning)
HORIZONS=(5,20,63,189,504)
REG_SPEED=(63,252)
BINS=9

def ranks(values):
    return rankdata(values)/len(values)-.5-.5/len(values)

def make():
    calendar=np.loadtxt(md.PROVIDER/"calendars/day.txt",dtype="datetime64[D]")
    lo=calendar.searchsorted(np.datetime64("2006-01-01"))
    hi=calendar.searchsorted(np.datetime64("2026-11-13"))
    dates=calendar[lo:hi]
    table=pd.read_csv(md.PROVIDER/"instruments/all.txt",sep="\t",header=None,names=["ticker","start","end"],dtype=str)
    table=table[table.ticker.str.fullmatch(r"SH(?:60[0135]|68[89])\d{3}|SZ(?:00[0123]|30[01])\d{3}")]
    stocks=np.array(sorted(table.ticker.unique()))
    mapping={s:i for i,s in enumerate(stocks)}
    n=len(stocks)
    member=np.zeros((len(dates),n),dtype=bool)
    for row in table.itertuples():
        a,b=np.searchsorted(dates,[np.datetime64(row.start),np.datetime64(row.end)+1])
        member[a:b,mapping[row.ticker]]=True
    c,o,vol,factor=[md.read_field(k,stocks,lo,hi) for k in ("close","open","volume","factor")]
    trade=member&np.isfinite(c)&(c>0)&(vol>0)
    prefix=np.vstack([np.zeros((1,n),dtype="i4"),trade.cumsum(0,dtype="i4")])
    elig=np.zeros_like(trade)
    elig[19:]=(prefix[20:]-prefix[:-20])==20
    # Unadjusted closing tick grid. The provider's close/factor ratio is in original price units.
    tick=np.where(factor>0,c/factor,np.nan)
    outside={}
    import hashlib
    fold=np.array([hashlib.sha256(str(t).encode()).digest()[0]%2 for t in stocks])
    em=np.zeros((len(HORIZONS),n,8),dtype="f4")
    count=np.zeros((len(HORIZONS),n),dtype="f4")
    sp=np.exp(-np.log(2)/np.array(HORIZONS,dtype="f4"))
    sc=np.exp(-np.log(2)/np.array(REG_SPEED,dtype="f4"))
    cond=np.zeros((2,n,4,3),dtype="f4")
    mass=np.zeros((2,n,4),dtype="f4")
    hist=np.zeros((n,4,BINS),dtype="f4")
    counts=np.zeros((n,4),dtype="f4")
    prob=np.full((2,4),.25)
    market_states=np.zeros((len(dates),2,12),dtype="f4")
    regimes=np.zeros((len(dates),2),dtype="i1")
    names=[f"{f}_hl{h}" for h in HORIZONS for f in ("rank","gap_rank","day_rank","positive","zero","risk","up_tail","down_tail")]
    names += [f"conditional_{h}_{z}_{f}" for h in REG_SPEED for z in range(4) for f in ("rank","gap","day")]
    names+=["nominal_price_rank","tick_zero","board_growth","history_mass"]
    for w in ("confirm",):
        orig=BASE/"panels"/w
        with np.load(orig/"index.npz") as z:
            ds,st,off,ticknames=(z[k] for k in ("dates","stock","offsets","tickers"))
        out=HERE/"panels"/w
        out.mkdir(parents=True,exist_ok=True)
        dest=np.lib.format.open_memmap(out/"history.npy","w+",dtype="f2",shape=(len(st),len(names)))
        emit=np.lib.format.open_memmap(out/"emissions.npy","w+",dtype="f2",shape=(len(st),4,BINS))
        ids=np.array([mapping[t] for t in ticknames])
        outside[w]=(ds,st,off,ids,dest,emit,out)
    market_stats=np.zeros((2,4),dtype="f4")
    board=np.array([s.startswith(("SH68","SZ30")) for s in stocks])
    for t in range(2,len(dates)):
        state=market_states[t]
        ok=elig[t-2]&trade[t-1]&trade[t]&(o[t]>0)&np.isfinite(o[t])
        st=np.flatnonzero(ok)
        if len(st)<80:
            continue
        ret=c[t,st]/c[t-1,st]-1
        gap=np.log(o[t,st]/c[t-1,st])
        day=np.log(c[t,st]/o[t,st])
        r,g,i=[ranks(z) for z in (ret,gap,day)]
        y=np.column_stack([r,g,i,(ret>1e-5)-.5,(abs(ret)<1e-5),abs(ret).clip(0,.22)*20,
                           ret>.045,ret<-.045])
        # Split by ticker so a receiving stock never supplies its realised common state.
        risk=em[2,st,5]/np.maximum(count[2,st],1)
        cat=np.zeros(len(st),dtype=int)
        for k in (0,1):
            src=fold[st]!=k
            cutoff=np.median(risk[src])
            high=risk[src]>=cutoff
            local_rank=ranks(ret[src])
            spread=local_rank[high].mean()-local_rank[~high].mean() if (~high).any() else 0.
            market=np.median(ret[src])
            z=int(market>=0)*2+int(spread>=0)
            regimes[t,k]=z
            cat[~src]=z
            prob[k]*=.99
            prob[k,z]+=.01
            observation=[market*40,spread*5,gap[src].mean()*40,day[src].mean()*40]
            market_stats[k]=.95*market_stats[k]+.05*np.array(observation)
            state[k]=np.r_[observation,market_stats[k],prob[k]]
        em*=sp[:,None,None]
        count*=sp[:,None]
        em[:,st]+=y[None]
        count[:,st]+=1
        cond*=sc[:,None,None,None]
        mass*=sc[:,None,None]
        cond[:,st,cat]+=y[None,:,:3]
        mass[:,st,cat]+=1
        hist*=sc[1]
        counts*=sc[1]
        bins=np.clip(((r+.5)*BINS).astype(int),0,BINS-1)
        hist[st,cat,bins]+=1
        counts[st,cat]+=1
        for w,(ds,arr,off,ids,dest,emit,out) in outside.items():
            d=ds.searchsorted(dates[t])
            if d>=len(ds) or ds[d]!=dates[t] or off[d]==off[d+1]:
                continue
            sl=slice(off[d],off[d+1])
            ix=ids[arr[sl]]
            mean=em[:,ix]/np.maximum(count[:,ix,None],1)
            # Sample-size shrinkage of conditional exposures toward the stock's long-run level.
            centered=(cond[:,ix]-mass[:,ix,:,None]*mean[3,:,:3][None,:,None,:])/(12+mass[:,ix,:,None])
            eprob=(hist[ix]+3)/(counts[ix,:,None]+3*BINS)
            add=np.column_stack([ranks(np.nan_to_num(tick[t,ix],nan=0)),abs(c[t,ix]/c[t-1,ix]-1)<1e-5,
                                 board[ix],np.log1p(count[4,ix])/7])
            dest[sl]=np.column_stack([mean.transpose(1,0,2).reshape(len(ix),-1),
                                     centered.transpose(1,0,2,3).reshape(len(ix),-1),add])
            emit[sl]=eprob
    for w,(ds,arr,off,ids,dest,emit,out) in outside.items():
        dest.flush()
        emit.flush()
        ix=np.searchsorted(dates,ds)
        np.testing.assert_array_equal(dates[ix],ds)
        np.save(out/"market.npy",market_states[ix])
        np.save(out/"realized_regime.npy",regimes[ix])
        np.save(out/"fold.npy",fold[ids].astype("i1"))
        (out/"ready.json").write_text(json.dumps(dict(names=names,rows=len(arr),source=digest(Path(__file__)),
                                                      start=str(dates[0]),last=str(ds[-1]))))
        print(w,len(arr),flush=True)

if __name__=="__main__":
    make()
