"""Point-in-time characteristic portfolio prices and Bayesian stock-level risk exposures."""
import hashlib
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
CENTERS=np.array([-18,-10,-6,-3.8,-2.5,-1.6,-1.,-.6,-.32,-.14,-.045,0,.045,.14,.32,.6,1.,1.6,2.5,3.8,6,10,18],dtype="f4")
CUT=(CENTERS[1:]+CENTERS[:-1])/2
K=7

def r(v):
    x=rankdata(np.nan_to_num(v,nan=0,posinf=0,neginf=0))
    return ((x-.5)/len(x)-.5)*np.sqrt(12)

def make():
    cal=np.loadtxt(md.PROVIDER/"calendars/day.txt",dtype="datetime64[D]")
    lo,hi=np.searchsorted(cal,[np.datetime64("2006-01-01"),np.datetime64("2026-11-13")]);ds=cal[lo:hi]
    base=md.PROVIDER/"instruments"
    def intervals(name):
        return pd.read_csv(base/(name+".txt"),sep="\t",header=None,names=["ticker","start","end"],dtype=str)
    ls=intervals("all")
    ls=ls[ls.ticker.str.fullmatch(r"SH(?:60[0135]|68[89])\d{3}|SZ(?:00[0123]|30[01])\d{3}")]
    names=np.asarray(sorted(ls.ticker.unique()));n=len(names);lookup={v:i for i,v in enumerate(names)}
    def matrix(table):
        out=np.zeros((len(ds),n),dtype=bool)
        for row in table.itertuples():
            if row.ticker not in lookup:continue
            a,b=ds.searchsorted([np.datetime64(row.start),np.datetime64(row.end)+1])
            out[a:b,lookup[row.ticker]]=True
        return out
    member=matrix(ls)
    ix300,ix500,ix1000=[matrix(intervals(nm)) for nm in ("csi300","csi500","csi1000")]
    close,op,vol,amt=[md.read_field(k,names,lo,hi) for k in ("close","open","volume","amount")]
    trade=member&(close>0)&(op>0)&(vol>0)
    pre=np.vstack([np.zeros((1,n),dtype="i4"),trade.cumsum(0,dtype="i4")])
    elig=np.zeros_like(trade);elig[19:]=pre[20:]-pre[:-20]==20
    fold=np.asarray([hashlib.sha256(str(v).encode()).digest()[0]%2 for v in names])
    observed=np.zeros((n,5),dtype="f4")
    # Population Gram and stock-specific response covariances, with effective sample size shrinkage.
    gram=np.repeat(np.eye(K)[None],2,axis=0);cross=np.zeros((n,K));count=np.zeros(n)
    scenario=np.zeros((2,4,K))
    path=np.zeros((5,n,6),dtype="f4");mass=np.zeros((5,n),dtype="f4")
    decay=np.exp(-np.log(2)/np.array([2,8,24,80,252],dtype="f4"))
    hist=np.zeros((n,len(CENTERS)),dtype="f4")
    smooth=np.exp(-np.log(2)/126.)
    ref=np.exp(-.5*(CENTERS/2.0)**2)*np.r_[np.diff(CUT)[:1],np.diff(CUT),np.diff(CUT)[-1:]]
    ref=ref/ref.sum()
    feature_names=[f"res_{v}_{h}" for h in (2,8,24,80,252) for v in ("total","gap","body","abs","left","right")]
    feature_names+=["continuous_"+k for k in ("mkt","size","liquidity","vol","reversal","gap","momentum")]
    feature_names+=["sd_res","res_skew","res_tail","reversal_2v24","momentum_24v252","gap_body_8",
                    "index300","index500","index1000","cohort","risk_sample","res_risk_price"]
    targets={}
    for name in ("confirm",):
        with np.load(BASE/f"panels/{name}/index.npz") as z:
            dates,st,off,tickers=[z[k] for k in ("dates","stock","offsets","tickers")]
        p=HERE/f"panels/{name}";p.mkdir(parents=True,exist_ok=True)
        def alloc(k,shape):return np.lib.format.open_memmap(p/(k+".npy"),"w+",dtype="f2",shape=shape)
        targets[name]=(dates,st,off,np.array([lookup[t] for t in tickers]),p,alloc("style",(len(st),len(feature_names))),
                       alloc("residual",(len(st),len(CENTERS))),alloc("loadings",(len(st),K)),
                       np.zeros((len(dates),2,4,K),dtype="f4"))
    for t in range(21,len(ds)):
        valid=elig[t-1]&trade[t];idx=np.flatnonzero(valid)
        if len(idx)<60:continue
        # Donor portfolios and risk instruments are formed from the information at t-1.
        def instruments(ids,j):
            state=observed[ids]
            cohort=3*ix300[j,ids].astype(float)+2*ix500[j,ids]+ix1000[j,ids]
            return np.column_stack([np.ones(len(ids)),r(cohort),*[r(v) for v in state.T]])
        prev=instruments(idx,t-1)
        g=100*np.log(op[t,idx]/close[t-1,idx])
        body=100*np.log(close[t,idx]/op[t,idx])
        pay=np.column_stack([g,body]).clip(-25,25)
        delta=np.zeros((len(idx),3));delta[:,1:]=pay
        delta[:,0]=pay.sum(1)
        for k in (0,1):
            src=fold[idx]!=k;recv=~src;ids=idx[recv]
            a=prev[src]
            factors=np.linalg.solve(a.T@a/len(a)+.04*np.eye(K),a.T@pay[src]/len(a))
            total=factors.sum(-1)
            # The pre-update posterior alone measures today's unexpected return.
            beta=(cross[ids]@np.linalg.inv(gram[k]+.12*np.eye(K)).T+18*prev[recv])/(count[ids,None]+18)
            beta=beta.clip(-6,6)
            shock=pay[recv]-beta@factors
            delta[recv]=np.column_stack([shock.sum(1),shock])
            gram[k]=smooth*gram[k]+(1-smooth)*np.outer(total,total)
            cross[ids]=smooth*cross[ids]+np.outer(pay[recv].sum(-1),total)
            count[ids]=smooth*count[ids]+1
            market=np.median(pay[src].sum(1))
            risk=observed[idx[src],1];high=risk>=np.median(risk)
            local=r(pay[src].sum(1));spread=local[high].mean()-local[~high].mean() if (~high).any() else 0
            state=2*int(market>=0)+int(spread>=0)
            scenario[k,state]=.975*scenario[k,state]+.025*total
        resid=delta[:,0].clip(-24,24)
        path*=decay[:,None,None];mass*=decay[:,None]
        path[:,idx]+=np.column_stack([resid,delta[:,1:],abs(resid),np.maximum(-resid,0)**2,np.maximum(resid,0)**2])
        mass[:,idx]+=1
        hist*=smooth;hist[idx,np.searchsorted(CUT,resid)]+=1
        observed[idx,0]=.965*observed[idx,0]+.035*np.log(np.maximum(amt[t,idx],1))
        observed[idx,1]=.97*observed[idx,1]+.03*abs(pay.sum(1))
        observed[idx,2]=.7*observed[idx,2]+.3*pay.sum(1)
        observed[idx,3]=.85*observed[idx,3]+.15*g
        observed[idx,4]=.98*observed[idx,4]+.02*pay.sum(1)
        for name,(dates,stocks,off,mp,p,x,histout,loads,scs) in targets.items():
            j=dates.searchsorted(ds[t])
            if j>=len(dates) or dates[j]!=ds[t]:continue
            scs[j]=scenario
            if off[j]==off[j+1]:continue
            sl=slice(off[j],off[j+1]);ids=mp[stocks[sl]]
            today=instruments(ids,t)
            beta=np.empty((len(ids),K))
            for k in (0,1):
                use=fold[ids]==k;sub=ids[use]
                beta[use]=(cross[sub]@np.linalg.inv(gram[k]+.12*np.eye(K)).T+18*today[use])/(count[sub,None]+18)
            beta=beta.clip(-6,6)
            v=path[:,ids]/np.maximum(mass[:,ids,None],1)
            prob=(hist[ids]+12*ref)/(hist[ids].sum(1,keepdims=True)+12)
            avg=prob@CENTERS;sd=np.sqrt(np.maximum(prob@(CENTERS**2)-avg**2,.001))
            skew=(prob@CENTERS**3-3*avg*(prob@CENTERS**2)+2*avg**3)/(sd**3)
            cohort=3*ix300[t,ids].astype(float)+2*ix500[t,ids]+ix1000[t,ids]
            vals=np.column_stack([v.transpose(1,0,2).reshape(len(ids),-1),beta,sd,skew,prob[:,abs(CENTERS)>=3.8].sum(1),
                 v[0,:,0]-v[2,:,0],v[2,:,0]-v[4,:,0],v[1,:,1]-v[1,:,2],ix300[t,ids],ix500[t,ids],ix1000[t,ids],cohort,
                 np.log1p(count[ids]),v[2,:,3]*beta[:,0]])
            x[sl]=md.date_rank(vals);histout[sl]=prob;loads[sl]=beta
    for k,(dates,stocks,off,mp,p,x,histout,loads,scs) in targets.items():
        x.flush();histout.flush();loads.flush()
        np.save(p/"scenarios.npy",scs)
        (p/"ready.json").write_text(json.dumps(dict(width=len(feature_names),names=feature_names,rows=len(stocks),source=digest(Path(__file__)))))
        print(k,len(stocks),flush=True)
if __name__=="__main__":make()
