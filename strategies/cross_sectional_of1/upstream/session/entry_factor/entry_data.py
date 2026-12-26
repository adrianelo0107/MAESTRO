"""Time-aligned observations, disjoint stock-donor states, and train-only initial estimates."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"joint_factor"))
from stockdata import JointData,origin,coordinate,archive,period,vintage,basis,augment,md,digest,teacher_path
CFG=json.loads((HERE/"protocol.json").read_text())

def align(w):
    dts,off,stock,mdays,mp=coordinate(w)
    _,exp,_=origin(w)
    with np.load(exp/"cache/index.npz") as z:
        off0,st0=z["offsets"],z["stock"]
    out=np.full(len(stock),-1,dtype="i4")
    for d in np.flatnonzero(np.diff(off)):
        j=mdays[d]
        if j<0 or off0[j]==off0[j+1]: continue
        sl=slice(off[d],off[d+1]); os=slice(off0[j],off0[j+1])
        ix=st0[os].searchsorted(mp[stock[sl]])
        np.testing.assert_array_equal(st0[os][ix],mp[stock[sl]])
        out[sl]=off0[j]+ix
    root=HERE/f"mapping/{w}"
    root.mkdir(exist_ok=True,parents=True)
    np.save(root/"row.npy",out)

class EntryData(JointData):
    def __init__(self,w,s,device="cuda",labels=False):
        super().__init__(w,s,device=device,labels=labels,history=False)
        p=HERE/f"panels/{archive(w)}"
        self.extra=torch.from_numpy(np.load(p/"exposure.npy",mmap_mode="c"))
        self.path=torch.from_numpy(np.load(p/"path_prior.npy",mmap_mode="c"))
        self.map=np.load(HERE/f"mapping/{w}/row.npy",mmap_mode="r")
        self.gru=torch.from_numpy(np.load(origin(w)[1]/f"cache/{s}/x.npy",mmap_mode="c"))
        self.state=torch.from_numpy(np.load(self.dir/"state.npy")).to(device)
        if labels:
            self.entry=np.load(p/"entry.npy",mmap_mode="r")
        self.device=torch.device(device)

    def sample(self,days,rng=None,labels=False):
        days=np.asarray(days)
        picks=[]; weights=[]
        for d in days:
            if rng is None:
                ix=np.arange(self.off[d+1]-self.off[d])
                wt=np.ones(len(ix))
            else:
                v0,v1=self.rest[d],self.group[d]
                i0,i1=(rng.choice(v,min(len(v),k),replace=False) for v,k in ((v0,320),(v1,192)))
                ix=np.r_[i0,i1]
                wt=np.r_[np.full(len(i0),len(v0)/max(1,len(i0))),np.full(len(i1),len(v1)/max(1,len(i1)))]
            picks.append(ix+self.off[d]);weights.append(wt)
        n=max(map(len,picks)); ix=np.empty((len(days),n),dtype="i8"); wt=np.zeros(ix.shape,dtype="f4")
        for i,p in enumerate(picks):
            ix[i]=p[0];ix[i,:len(p)]=p;wt[i,:len(p)]=weights[i]
        rows=torch.from_numpy(ix);device=self.device
        def tensor(x):return torch.as_tensor(x,device=device)
        mapped=self.map[ix]
        assert np.min(mapped)>=0
        fold=self.fold[rows].to(device).long()
        pi=self.prior[days][torch.arange(len(days),device=device)[:,None],fold]
        x=self.x[rows].to(device).float()
        emission=self.emit[rows].to(device).float()
        old=self.anchor[rows].to(device)
        path=self.path[rows].to(device).float().clamp_min(.0001)
        path=path/path.sum(-1,keepdim=True)
        add=self.extra[rows].to(device).float()
        raw=self.gru[torch.from_numpy(mapped.astype("i8"))].to(device)
        hidden=torch.cat([raw[:,:,:8],raw[:,:,26:58]],-1)
        # Periodic and price-grid exposures, original frozen score and all historical entry chances are visible to every control.
        a=basis(torch.cat([augment(x,emission,pi),old[:,:,:2],add,4*(path-1/9)],-1))
        market=self.state[days][torch.arange(len(days),device=device)[:,None],fold]
        model=dict(a=a,prior=path,market=market,pi=pi,h=hidden,mem=tensor(self.mem[ix]),fold=fold,w=tensor(wt))
        if labels:
            model.update(y=self.y[rows].to(device),yc=self.large_y[rows].to(device),cat=tensor(self.entry[ix].astype("i8")),
                         z=tensor(self.reg[days+1].astype("i8")))
        return model

def init(w,s):
    ds=EntryData(w,s,labels=True)
    days=period(ds.dates,*CFG["windows"][w]["train"])
    qs=[];gs=[]
    for d in days:
        b=ds.sample([d],labels=True);a=b["a"][0]
        for k,key in enumerate(("y","yc")):
            y=b[key][0];ok=y.isfinite();x=a[ok]
            if len(qs)<=k:
                qs.append(torch.zeros(a.size(1),a.size(1),dtype=torch.float64,device=ds.device))
                gs.append(torch.zeros(a.size(1),dtype=torch.float64,device=ds.device))
            if len(x)>1:
                v=x-x.mean(0)
                qs[k]+=v.T@v/len(v);gs[k]+=v.T@y[ok]/len(v)
    eye=torch.eye(len(gs[0]),device=ds.device,dtype=torch.float64)
    q0,q1=(v/len(days) for v in qs);g0,g1=(v/len(days) for v in gs)
    global_coef=torch.linalg.solve(q0+.12*eye,g0)
    local_coef=torch.linalg.solve(q1+.4*eye,g1-q1@global_coef)
    folder=HERE/f"init/{w}/{s}"
    folder.mkdir(exist_ok=True,parents=True)
    torch.save(torch.stack([global_coef,local_coef]).cpu().float(),folder/"ridge.pt")
    print(w,s,len(days),len(global_coef),flush=True)
if __name__=="__main__":
    torch.set_num_threads(1)
    if sys.argv[1]=="align":align(sys.argv[2])
    else:init(sys.argv[2],int(sys.argv[3]))
