"""Balanced date sampling and payoff supervision. Inference has no outcome argument."""
import json
import numpy as np
import torch
from data import ROOT,SPEC,normalized,period

class Panel:
    def __init__(self,w,device="cuda",with_labels=False):
        self.w=w
        self.dir=ROOT/"panels"/w
        self.device=torch.device(device)
        with np.load(self.dir/"index.npz") as z:
            self.dates,self.off,self.stock,self.member=[z[k] for k in ("dates","offsets","stock","member")]
        self.x=torch.from_numpy(np.load(self.dir/"x.npy")).to(device)
        self.market=torch.from_numpy(np.load(self.dir/"market.npy")).to(device)
        self.pools=[None]*len(self.dates)
        for d,(a,b) in enumerate(zip(self.off[:-1],self.off[1:])):
            mem=self.member[a:b]
            self.pools[d]=np.flatnonzero(mem),np.flatnonzero(~mem)
        if with_labels:
            self.outcomes=np.load(self.dir/"legs.npy",mmap_mode="r")
            train=period(self.dates,*SPEC["train"][w])
            val=period(self.dates,SPEC["validation"][w],SPEC["validation"][w])
            targets=np.zeros((len(self.stock),3),dtype="f4")
            for d in np.r_[train,val]:
                a,b=self.off[d:d+2]
                leg=self.outcomes[a:b]
                obs=np.isfinite(leg).all(1)
                y,g,i=[normalized(col[obs]) for col in leg.T]
                targets[a:b,0]=obs
                targets[a:b][obs,1]=(y+g-i)/2
                targets[a:b][obs,2]=(y+i-g)/2
            self.target=torch.from_numpy(targets).to(device)

    def batch(self,days,rng=None,supervised=False):
        positions=[]
        weights=[]
        for d in days:
            mem,rest=self.pools[d]
            n=len(mem)+len(rest)
            if rng is None or n<=640:
                pos=np.arange(n)
                wt=np.ones(n,dtype="f4")
            else:
                first=rng.choice(n,512,replace=False)
                available=np.setdiff1d(mem,first,assume_unique=True)
                pos=np.r_[first,rng.choice(available,min(128,len(available)),replace=False)]
                ismem=self.member[self.off[d]+pos]
                wt=np.where(ismem,len(mem)/max(ismem.sum(),1),len(rest)/max((~ismem).sum(),1)).astype("f4")
            positions.append(pos+self.off[d])
            weights.append(wt)
        size=max(map(len,positions))
        idx=np.zeros((len(days),size),dtype="i8")
        wt=np.zeros(idx.shape,dtype="f4")
        for i,(p,v) in enumerate(zip(positions,weights)):
            idx[i,:len(p)]=p
            wt[i,:len(p)]=v
        gi=torch.as_tensor(idx,device=self.device)
        result=self.x[gi].float(),self.market[days],torch.as_tensor(wt,device=self.device)
        return (*result,self.target[gi]) if supervised else result

def basis(x):
    return torch.cat((x,x.square()-1),dim=-1)

def ridge(panel,days):
    width=panel.x.shape[1]*2
    gram=torch.zeros(width,width,device=panel.device,dtype=torch.float64)
    rhs=torch.zeros(width,2,device=panel.device,dtype=torch.float64)
    for d in days:
        x,_,wt,target=panel.batch([d],supervised=True)
        keep=target[0,:,0]>0
        a=basis(x[0,keep])
        a=a-a.mean(0)
        y=target[0,keep,1:]
        gram+=a.T@a/len(a)
        rhs+=a.T@y/len(a)
    mat=gram/len(days)+.1*torch.eye(width,device=gram.device)
    return torch.linalg.solve(mat,rhs/len(days)).float().cpu()

if __name__=="__main__":
    import sys
    w=sys.argv[1]
    ds=Panel(w,with_labels=True)
    coef=ridge(ds,period(ds.dates,*SPEC["train"][w]))
    torch.save(coef,ds.dir/"ridge.pt")
    print(w,tuple(coef.shape),flush=True)
