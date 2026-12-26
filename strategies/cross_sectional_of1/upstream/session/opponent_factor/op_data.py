"""Causal Bayesian risk features, full-universe and CSI300 empirical-opponent supervision."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
sys.path.insert(0,str(BASE/"entry_factor"))
from entry_data import EntryData,archive,period,vintage,basis,augment,md,digest,teacher_path
from filter import CENTERS
CFG=json.loads((HERE/"protocol.json").read_text())

class OpponentData(EntryData):
    def __init__(self,w,s,device="cuda",labels=False):
        super().__init__(w,s,device=device,labels=labels)
        p=HERE/f"panels/{archive(w)}"
        self.style=torch.from_numpy(np.load(p/"style.npy",mmap_mode="c"))
        self.resid=torch.from_numpy(np.load(p/"residual.npy",mmap_mode="c"))
        self.beta=torch.from_numpy(np.load(p/"loadings.npy",mmap_mode="c"))
        self.draws=torch.from_numpy(np.load(p/"scenarios.npy")).to(device)
        if labels:
            outcome=np.full(len(self.stock),np.nan,dtype="f4")
            for d in period(self.dates,*CFG["windows"][w]["train"]):
                a,b=self.off[d:d+2];ret=self.real[a:b,0];ok=np.isfinite(ret)
                bench=np.sort(ret[ok&self.mem[a:b]])
                if not len(bench):continue
                outcome[a:b][ok]=((bench.searchsorted(ret[ok],"left")+bench.searchsorted(ret[ok],"right"))/(2*len(bench))-.5)*np.sqrt(12)
            self.op_y=torch.from_numpy(outcome)

    def batch_op(self,days,rng=None,labels=False,permutation=None):
        days=np.asarray(days);sel=[];weight=[]
        for day in days:
            if rng is not None:
                groups=(self.rest[day],self.group[day])
                picks=[rng.choice(v,min(len(v),k),replace=False) for v,k in zip(groups,(320,192))]
                ix=np.concatenate(picks);wt=np.concatenate([np.full(len(p),len(v)/max(1,len(p))) for p,v in zip(picks,groups)])
            else:
                ix=np.arange(self.off[day+1]-self.off[day]);wt=np.ones(len(ix))
            sel.append(ix+self.off[day]);weight.append(wt)
        n=max(map(len,sel));ix=np.empty((len(days),n),dtype="i8");wt=np.zeros_like(ix,dtype="f4")
        for i,p in enumerate(sel):
            ix[i]=p[0];ix[i,:len(p)]=p;wt[i,:len(p)]=weight[i]
        rows=torch.from_numpy(ix);dev=self.device
        def tensor(v):return torch.as_tensor(v,device=dev)
        def pick(table):return table[rows].to(dev).float()
        fold=self.fold[rows].to(dev).long();rr=torch.arange(len(days),device=dev)[:,None]
        pi=self.prior[days][rr,fold]
        path=pick(self.path);path=path/path.sum(-1,keepdim=True).clamp_min(.001)
        h=pick(self.resid);h=h.clamp_min(.00001);h=h/h.sum(-1,keepdim=True)
        beta=pick(self.beta);f=self.draws[days][rr,fold]
        visible=torch.cat([augment(pick(self.x),pick(self.emit),pi),pick(self.anchor)[:,:,:2],pick(self.extra),4*(path-1/9),pick(self.style)],-1)
        raw=self.gru[torch.as_tensor(self.map[ix].astype("i8"))].to(dev)
        hidden=torch.cat([raw[:,:,:8],raw[:,:,26:58]],-1)
        b=dict(a=basis(visible),h=hidden,res=h,beta=beta,f=f,pi=pi,w=tensor(wt),mem=tensor(self.mem[ix]),fold=fold)
        if labels:
            lab=self.reg[(days if permutation is None else permutation[days])+2]
            b.update(y=self.y[rows].to(dev),yc=self.op_y[rows].to(dev),ret=tensor(self.real[ix,0]*100),z=tensor(lab.astype("i8")))
        return b

def init(w,s):
    ds=OpponentData(w,s,labels=True)
    tr=period(ds.dates,*CFG["windows"][w]["train"]);qs=[];gs=[]
    for d in tr:
        b=ds.batch_op([d],labels=True);xx=b["a"][0]
        for i,key in enumerate(("y","yc","yc")):
            y=b[key][0];keep=y.isfinite()
            if i==2:keep=keep&b["mem"][0]
            a=xx[keep]
            if len(qs)<=i:
                qs.append(torch.zeros(xx.size(1),xx.size(1),dtype=torch.float64,device=ds.device));gs.append(torch.zeros_like(qs[-1][0]))
            if len(a)>1:
                a=a-a.mean(0);qs[i]+=a.T@a/len(a);gs[i]+=a.T@y[keep]/len(a)
    q=[v/len(tr) for v in qs];g=[v/len(tr) for v in gs]
    eye=torch.eye(len(g[0]),device=ds.device,dtype=torch.float64);c0=torch.linalg.solve(q[0]+.12*eye,g[0])
    c1=torch.linalg.solve(.5*(q[1]+q[2])+.30*eye,.5*(g[1]+g[2])+.30*c0)
    dest=HERE/f"init/{w}/{s}";dest.mkdir(exist_ok=True,parents=True)
    torch.save(torch.stack([c0,c1]).cpu().float(),dest/"ridge.pt")
    print(w,s,len(c0),flush=True)
if __name__=="__main__":
    torch.set_num_threads(1)
    init(sys.argv[1],int(sys.argv[2]))
