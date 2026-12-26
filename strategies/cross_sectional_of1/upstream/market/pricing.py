"""Cross-sectional conditional rank prediction and factor-scenario training."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F
from market_data import HERE, HOME, LATE, PLAN, date_rank, layout

ARMS=["core","price_only","plain","economic","sham"]
BLEND=[0.,.25,.5,.75,1.]

def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def standard(a):
    a=np.asarray(a,dtype="f8")
    return (a-a.mean(axis=0))/np.maximum(a.std(axis=0),1e-7)

def period(dates,start,end):
    return np.flatnonzero((dates[:-2]>=np.datetime64(f"{start}-01-01"))&
                          (dates[2:]<=np.datetime64(f"{end}-12-31")))

class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        from networks import History
        self.context=History(48)
        self.latent=nn.Sequential(nn.Linear(48,48),nn.SiLU(),nn.Linear(48,8))

    def forward(self,x):
        return self.latent(self.context(x))

class Inputs:
    def __init__(self,window,seed,device):
        panel,exp,rank=layout(window)
        self.window,self.seed,self.device=window,seed,device
        sys.path.insert(0,str(layout("late" if window=="confirm" else window)[1]))
        self.adapter=Adapter().to(device)
        sel=json.loads((rank/f"runs/{seed}/selection.json").read_text())["rank"]
        self.blend=sel["blend"]
        self.ck=rank/f"runs/{seed}/init0/rank_0/epoch_{sel['epoch']}.pt"
        self.adapter.load_state_dict(torch.load(self.ck,weights_only=True,map_location=device)["adapter"])
        self.adapter.eval()
        normalization=layout("late" if window=="confirm" else window)[1]/f"runs/{seed}/normalization_ridge.npz"
        with np.load(normalization) as z:
            self.xm,self.xs=(torch.as_tensor(z[k],device=device) for k in ["xm","xs"])
        self.market=np.load(exp/f"cache/{seed}/market.npy")
        self.market_z=(self.market-self.xm.cpu().numpy()[78:])/self.xs.cpu().numpy()[78:]
        self.raw=np.load(exp/f"cache/{seed}/x.npy",mmap_mode="r")
        self.base=np.load(exp/f"cache/{seed}/base.npy",mmap_mode="r")
        self.price=np.load(HERE/f"features/{window}/price.npy",mmap_mode="r")
        with np.load(exp/"cache/index.npz") as z:
            self.days,self.off,self.stock=(z[k] for k in ["dates","offsets","stock"])
        np.testing.assert_array_equal(self.days,np.load(panel/"calendar.npy"))
        names=np.load(panel/"tickers.npy")
        self.folds=np.array([hashlib.sha256(str(n).encode()).digest()[0]%2 for n in names])
        self.members=np.load(panel/"csi300.npy",mmap_mode="r")
        assert len(self.price)==len(self.raw)==len(self.base)==len(self.stock)==self.off[-1]

    @torch.inference_mode()
    def data(self,d):
        sl=slice(self.off[d],self.off[d+1])
        ids=self.stock[sl]
        x=self.raw[sl]
        xx=torch.as_tensor(x.copy(),device=self.device)
        m=torch.as_tensor(self.market[d],device=self.device)
        xx=torch.cat((xx,m[None].expand(len(x),-1)),1)
        h=self.adapter((xx-self.xm)/self.xs)
        head=(h*F.normalize(m[:8],dim=0)).sum(1).cpu().numpy()
        base=self.base[sl]
        legacy=base+self.blend*max(float(base.astype(float).std()),1e-8)*head
        anchor=date_rank(legacy)
        b=x[:,:8].astype(float)
        alpha=base.astype(float)*100-b@self.market[d,:8]
        bstd=standard(b).clip(-5,5)
        # Use archived price/volume signals, nonlinear thresholds and ranker's view.
        old=date_rank(x[:,58:])
        core=np.column_stack([anchor,date_rank(base),bstd,old,old*old-1])
        price=self.price[sl]
        phi=np.column_stack([price,price[:,:28]**2-1])
        full=np.column_stack([core,phi])
        return dict(ids=ids,base=base,legacy=legacy,anchor=anchor,beta=bstd,alpha=alpha,
                    group=self.folds[ids],core=core,price_only=phi,plain=full)

class Scenarios:
    def __init__(self,seed):
        self.seed=seed
        self.factors=[]
        self.states=[]
        self.days=[]

    def targets(self,d,state,x,y):
        # y and alpha use percentage points. All comparisons have the same observed parents.
        ok=np.isfinite(y)
        r=y[ok]
        b=x["beta"][ok]
        net=r-x["alpha"][ok]
        group=x["group"][ok]
        original=date_rank(r)
        economic,sham=original.copy(),original.copy()
        f=[]
        rng=np.random.default_rng([self.seed,int(d),733])
        hist=np.where(np.asarray(self.days,dtype=int)<=d-2)[0][-504:]
        draws=[]
        if len(hist)>=32:
            dist=np.mean((np.asarray(self.states)[hist]-state)**2,axis=1)
            nearest=hist[np.argsort(dist,kind="stable")[:64]]
            draws=rng.choice(nearest,8,replace=False)
        self_max=0.
        for g in (0,1):
            src=group!=g
            target=np.flatnonzero(~src)
            a=b[src]-b[src].mean(0)
            z=np.clip(net[src],*np.quantile(net[src],[.01,.99]))
            fit=np.linalg.solve(a.T@a/len(a)+.1*np.eye(8),a.T@(z-z.mean())/len(a))
            f.append(fit)
            if len(draws):
                donors=np.array([self.factors[i][g] for i in draws])
                delta=.75*b[target]@(donors-fit).T
                perm=rng.permutation(len(target))
                # A separate complete pseudo-section per receiver half and common draw.
                for j in range(len(draws)):
                    scenario=r.copy()
                    scenario[target]+=delta[:,j]
                    economic[target]+=date_rank(scenario)[target]
                    scenario[target]=r[target]+delta[perm,j]
                    sham[target]+=date_rank(scenario)[target]
                self_max=max(self_max,float(np.abs(delta).max()))
        self.factors.append(np.asarray(f))
        self.states.append(state.copy())
        self.days.append(int(d))
        return ok,np.column_stack((original,economic/(1+len(draws)),sham/(1+len(draws)))),len(draws),self_max

def matrix(x,arm):
    return x[arm] if arm in ["core","price_only"] else x["plain"]

def fit(data,labels,days,smoke):
    updates={}
    shocks=Scenarios(data.seed)
    accepted=0
    max_delta=0.
    for d in days:
        x=data.data(d)
        ok,targets,n,v=shocks.targets(d,data.market_z[d],x,labels[x["ids"],d].astype(float)*100)
        accepted+=int(n>0)
        max_delta=max(max_delta,v)
        ys=targets-targets.mean(0)
        for arm in ("core","price_only","plain"):
            a=matrix(x,arm)[ok].astype("f4")
            a-=a.mean(0)
            if arm not in updates:
                updates[arm]=[np.zeros((a.shape[1],a.shape[1])),np.zeros((a.shape[1],3))]
            updates[arm][0]+=(a.T@a)/len(a)
            updates[arm][1]+=(a.T@ys)/len(a)
    coefs={}
    for arm in ARMS:
        gram,rhs=updates[arm if arm in ("core","price_only") else "plain"]
        k={"economic":1,"sham":2}.get(arm,0)
        coefs[arm]=np.linalg.solve(gram/len(days)+.1*np.eye(len(gram)),rhs[:,k]/len(days))
    assert accepted>0 and max_delta>0
    return coefs,dict(days=len(days),scenario_days=accepted,max_abs_shift_pct=max_delta)

def score_models(x,coefs):
    return {a:standard(matrix(x,a)@coefs[a]) for a in ARMS}

def blend_score(anchor,p,b):
    return (1-b)*anchor+b*p

def corr(a,b):
    return float(np.corrcoef(a,b)[0,1])

def valid(data,labels,days,coefs):
    records=[]
    for d in days:
        x=data.data(d)
        ok=np.isfinite(labels[x["ids"],d])
        yr=rankdata(labels[x["ids"][ok],d])
        for arm,p in score_models(x,coefs).items():
            for w in ([1.] if arm=="price_only" else BLEND):
                s=blend_score(x["anchor"],p,w)
                records.append((str(data.days[d]),arm,w,corr(rankdata(s[ok]),yr)))
    df=pd.DataFrame(records,columns=["date","arm","blend","rankic"])
    avg=df.groupby(["arm","blend"]).rankic.mean().reset_index()
    best=avg.sort_values(["rankic","blend"],ascending=[False,True]).drop_duplicates("arm")
    return df,{row.arm:float(row.blend) for row in best.itertuples()}

def train(window,seed,device,smoke):
    cfg=PLAN["windows"][window]
    data=Inputs(window,seed,device)
    labels=np.load(layout(window)[0]/"label.npy",mmap_mode="r")
    days=period(data.days,*cfg["train"])
    dev=period(data.days,cfg["validation"],cfg["validation"])
    if smoke: days,dev=days[:38],dev[:3]
    out=HERE/"fits"/(f"smoke_{device}_{window}_{seed}" if smoke else f"{window}_{seed}")
    out.mkdir(exist_ok=True,parents=True)
    coefs,diagnostics=fit(data,labels,days,smoke)
    tab,mix=valid(data,labels,dev,coefs)
    tab.to_csv(out/"validation.csv.gz",index=False)
    np.savez(out/"weights.npz",**coefs)
    (out/"lock.json").write_text(json.dumps(dict(arm_weights=mix,seed=seed,window=window,
        diagnostics=diagnostics,train_maturity=str(data.days[days[-1]+2]),architecture=digest(HERE/"pricing.py"),
        design=digest(HERE/"design.json"),legacy_checkpoint=digest(data.ck),weights=digest(out/"weights.npz")),indent=2))
    print(window,seed,diagnostics,mix,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("window",choices=["paper","late"])
    p.add_argument("seed",type=int)
    p.add_argument("--device",default="cuda")
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    train(args.window,args.seed,args.device,args.smoke)
