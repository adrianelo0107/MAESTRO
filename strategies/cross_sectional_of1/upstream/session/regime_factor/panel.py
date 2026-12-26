"""Separate the market common-state prior from stock-level conditional return emissions."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE))
from data import md,period,digest
from dataset import basis
CFG=json.loads((HERE/"protocol.json").read_text())
WINDOWS=CFG["windows"]
CENTERS=np.sqrt(12)*((np.arange(9)+.5)/9-.5)

def archive(w):
    return WINDOWS[w]["data"]

def calendar_state(dates,v):
    rows=[]
    for d in range(len(dates)):
        lag=v[max(0,d-1)]
        five=v[max(0,d-4):d+1].mean(0)
        long=v[max(0,d-20):d+1].mean(0)
        date=dates[d].astype(object)
        season=np.r_[np.eye(5)[min(date.weekday(),4)],np.sin(date.month*np.pi/6),np.cos(date.month*np.pi/6),
                     date.day/31,(date.day<=4),(date.day>=26)]
        rows.append(np.column_stack((v[d],lag[:,:4],five[:,:8],long[:,:8],np.repeat(season[None,:],2,axis=0))))
    return np.asarray(rows)

def preprocess(data):
    origin=BASE/"panels"/data
    root=HERE/"panels"/data
    own=np.load(origin/"x.npy",mmap_mode="r")
    hist=np.load(root/"history.npy",mmap_mode="r")
    emit=np.load(root/"emissions.npy",mmap_mode="r")
    with np.load(origin/"index.npz") as z:
        dates,off=z["dates"],z["offsets"]
    path=root/"design.npy"
    x=np.lib.format.open_memmap(path,"w+",dtype="f2",shape=(len(own),own.shape[1]-20+hist.shape[1]+8))
    for d in np.flatnonzero(np.diff(off)):
        sl=slice(off[d],off[d+1])
        h=hist[sl].astype("f4")
        p=emit[sl].astype("f4")
        summary=np.column_stack([p@CENTERS,np.sum(p*CENTERS**2,axis=-1)])
        x[sl]=np.column_stack([own[sl,20:],md.date_rank(h),md.date_rank(summary)])
    x.flush()
    np.save(root/"state.npy",calendar_state(dates,np.load(root/"market.npy")).astype("f4"))
    (root/"design.json").write_text(json.dumps(dict(width=x.shape[1],source=digest(Path(__file__)),rows=len(x))))

def fit_prior(line):
    w=archive(line)
    root=HERE/"panels"/w
    with np.load(BASE/f"panels/{w}/index.npz") as z:
        dates=z["dates"]
    ds=period(dates,*WINDOWS[line]["train"])
    X=np.load(root/"state.npy")[ds]
    target=np.load(root/"realized_regime.npy")[ds+2]
    a=X.reshape(-1,X.shape[-1])
    center=a.mean(0)
    scale=a.std(0).clip(.05)
    lin=LogisticRegression(C=.02,max_iter=500,random_state=1)
    lin.fit(((a-center)/scale).clip(-5,5),target.ravel())
    assert np.array_equal(lin.classes_,np.arange(4))
    dest=HERE/f"init/{line}"
    dest.mkdir(parents=True,exist_ok=True)
    np.savez(dest/"prior.npz",center=center,scale=scale,coef=lin.coef_,intercept=lin.intercept_)
    return dest

def prior(w,line):
    a=np.load(HERE/f"panels/{w}/state.npy")
    with np.load(HERE/f"init/{line}/prior.npz") as z:
        post=softmax(((a-z["center"])/z["scale"]).clip(-5,5)@z["coef"].T+z["intercept"],axis=2)
    base=np.load(HERE/f"panels/{w}/market.npy")[:,:,8:12]
    return (.5*post+.5*base).clip(.045,.85).astype("f4")

class Data:
    def __init__(self,window,line,device="cuda",labels=False):
        w=archive(window)
        self.w,self.line=window,line
        self.device=torch.device(device)
        self.dir=HERE/f"panels/{w}"
        orig=BASE/f"panels/{w}"
        with np.load(orig/"index.npz") as z:
            self.dates,self.off,self.stock,self.mem=[z[k] for k in ("dates","offsets","stock","member")]
        self.x=torch.from_numpy(np.load(self.dir/"design.npy",mmap_mode="c"))
        self.emit=torch.from_numpy(np.load(self.dir/"emissions.npy",mmap_mode="c"))
        self.fold=torch.from_numpy(np.load(self.dir/"fold.npy")[self.stock].astype("i1"))
        pr=prior(w,line)
        self.prior=torch.from_numpy(pr/pr.sum(2,keepdims=True)).to(device)
        self.group=[np.flatnonzero(self.mem[a:b]) for a,b in zip(self.off[:-1],self.off[1:])]
        if labels:
            self.real=np.load(orig/"legs.npy",mmap_mode="r")
            self.reg=np.load(self.dir/"realized_regime.npy")
            train=period(self.dates,*WINDOWS[line]["train"])
            y=np.full(len(self.stock),np.nan,dtype="f4")
            for d in train:
                sl=slice(self.off[d],self.off[d+1])
                r=self.real[sl,0]
                valid=np.isfinite(r)
                y[sl][valid]=md.date_rank(r[valid])
            self.y=torch.as_tensor(y)

    def batch(self,days,rng=None,labels=False,permutation=None):
        picks=[]
        for d in days:
            a,b=self.off[d:d+2]
            if rng is None or b-a<=640:
                ix=np.arange(a,b)
            else:
                ix=rng.choice(b-a,512,replace=False)
                rest=np.setdiff1d(self.group[d],ix,assume_unique=True)
                ix=np.r_[ix,rng.choice(rest,min(len(rest),128),replace=False)]+a
            picks.append(ix)
        n=max(map(len,picks))
        idx=np.zeros((len(days),n),dtype="i8")
        mask=np.zeros(idx.shape,dtype="f4")
        for j,ix in enumerate(picks):
            idx[j,:len(ix)]=ix
            mm=self.mem[ix]
            d=days[j]
            count=self.off[d+1]-self.off[d]
            k=len(self.group[d])
            mask[j,:len(ix)]=np.where(mm,k/max(1,mm.sum()),(count-k)/max(1,(~mm).sum()))
        stored=torch.as_tensor(idx)
        fold=self.fold[stored].to(self.device).long()
        ids=torch.arange(len(days),device=self.device)[:,None]
        pi=self.prior[days][ids,fold]
        emit=self.emit[stored].to(self.device).float()
        ans=self.x[stored].to(self.device).float(),emit,pi,torch.as_tensor(mask,device=self.device),fold
        if labels:
            when=days if permutation is None else permutation[days]
            regime=torch.as_tensor(self.reg[when+2].astype("i8"),device=self.device)
            return (*ans,self.y[stored].to(self.device),regime)
        return ans

def fit_anchor(line):
    root=fit_prior(line)
    ds=Data(line,line,labels=True)
    tr=period(ds.dates,*WINDOWS[line]["train"])
    k=2*(ds.x.shape[1]+2)
    q=torch.zeros(k,k,dtype=torch.float64,device=ds.device)
    g=torch.zeros(k,dtype=torch.float64,device=ds.device)
    for d in tr:
        x,e,p,m,fold,y,z=ds.batch(np.array([d]),labels=True)
        a=basis(augment(x,e,p))[0,y[0].isfinite()]
        u=y[0,y[0].isfinite()]
        a-=a.mean(0)
        q+=a.T@a/len(a)
        g+=a.T@u/len(a)
    coeff=torch.linalg.solve(q/len(tr)+.1*torch.eye(k,device=ds.device),g/len(tr))
    torch.save(coeff.cpu().float(),root/"ridge.pt")

def augment(x,emit,pi):
    c=torch.as_tensor(CENTERS,device=x.device,dtype=x.dtype)
    e=emit@c
    mu=(pi*e).sum(-1)
    risk=(pi*(e-mu[:,:,None]).square()).sum(-1).sqrt()
    return torch.cat([x,mu[:,:,None]*5,risk[:,:,None]*4],dim=-1)

if __name__=="__main__":
    if sys.argv[1]=="prep":
        preprocess(sys.argv[2])
    else:
        fit_anchor(sys.argv[2])
