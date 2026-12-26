"""Align the original vintage-specific FactorVAE with tradable stock-day histories by ticker and date."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
RF=BASE/"regime_factor"
sys.path[:0]=[str(RF),str(BASE)]
from panel import Data,period,md,digest,archive,augment,basis
from pricing import Adapter
CFG=json.loads((HERE/"protocol.json").read_text())
STUDY=HERE/"bridge23/study"

def origin(w):
    if w=="bridge23":
        return STUDY/"base/panel",STUDY/"exposure",STUDY/"rank"
    return md.layout(w)

def vintage(w):
    return "late" if w=="confirm" else w

def teacher_path(w,s):
    return origin(vintage(w))[0].parent/f"runs/{s}/best.pt"

def coordinate(w):
    orig=origin(w)[0]
    with np.load(BASE/f"panels/{archive(w)}/index.npz") as z:
        dates,off,stock,tickers=[z[k] for k in ("dates","offsets","stock","tickers")]
    paneldates=np.load(orig/"calendar.npy")
    mdays=np.searchsorted(paneldates,dates)
    mapped=np.minimum(mdays,len(paneldates)-1)
    mdays[paneldates[mapped]!=dates]=-1
    lookup={t:i for i,t in enumerate(np.load(orig/"tickers.npy"))}
    ids=np.array([lookup.get(t,-1) for t in tickers])
    return dates,off,stock,mdays,ids

@torch.inference_mode()
def cache(w,s):
    panel,exp,rank=origin(w)
    dates,off,stock,days,ids=coordinate(w)
    orig=origin(vintage(w))[1]
    sys.path.append(str(orig))
    encoder=Adapter().cuda().eval()
    selection=json.loads((rank/f"runs/{s}/selection.json").read_text())["rank"]
    ck=rank/f"runs/{s}/init0/rank_0/epoch_{selection['epoch']}.pt"
    encoder.load_state_dict(torch.load(ck,weights_only=True,map_location="cuda")["adapter"])
    with np.load(orig/f"runs/{s}/normalization_ridge.npz") as z:
        xm,xs=[torch.as_tensor(z[k],device="cuda") for k in ("xm","xs")]
    with np.load(exp/"cache/index.npz") as z:
        ods,oof,ost=[z[k] for k in ("dates","offsets","stock")]
    np.testing.assert_array_equal(ods,np.load(panel/"calendar.npy"))
    raw=np.load(exp/f"cache/{s}/x.npy",mmap_mode="r")
    teacher=np.load(exp/f"cache/{s}/base.npy",mmap_mode="r")
    market=np.load(exp/f"cache/{s}/market.npy")
    out=HERE/f"cache/{w}/{s}"
    out.mkdir(exist_ok=True,parents=True)
    buf=np.lib.format.open_memmap(out/"summary.npy","w+",dtype="f4",shape=(len(stock),4))
    buf[:]=np.nan
    count=0
    for d in np.flatnonzero(np.diff(off)):
        od=days[d]
        if od<0 or oof[od+1]==oof[od]:
            continue
        a,b=off[d:d+2]
        oa,ob=oof[od:od+2]
        target=ids[stock[a:b]]
        ix=np.searchsorted(ost[oa:ob],target)
        assert np.all(ix<ob-oa) and np.array_equal(ost[oa+ix],target)
        xx=torch.as_tensor(raw[oa:ob].copy(),device="cuda")
        m=torch.as_tensor(market[od],device="cuda")
        xx=torch.cat([xx,m[None].expand(len(xx),-1)],1)
        head=(encoder((xx-xm)/xs)*F.normalize(m[:8],dim=0)).sum(1).cpu().numpy()
        rawscore=teacher[oa:ob]
        rerank=rawscore+selection["blend"]*max(float(rawscore.astype(float).std()),1e-8)*head
        buf[a:b]=np.column_stack([md.date_rank(rawscore),md.date_rank(rerank),rawscore,rerank])[ix]
        count+=int(b-a)
    buf.flush()
    (out/"ready.json").write_text(json.dumps(dict(teacher=digest(teacher_path(w,s)),rank=digest(ck),rows=count,source=digest(Path(__file__)))))
    print(w,s,count,flush=True)

class JointData(Data):
    def __init__(self,w,s,device="cuda",labels=False,history=True):
        super().__init__(w,vintage(w),device,labels)
        _,_,_,self.mdays,mp=coordinate(w)
        self.orig_stock=mp[self.stock]
        self.anchor=torch.from_numpy(np.load(HERE/f"cache/{w}/{s}/summary.npy",mmap_mode="c"))
        self.rest=[np.flatnonzero(~self.mem[a:b]) for a,b in zip(self.off[:-1],self.off[1:])]
        if history:
            self.history=torch.from_numpy(np.load(origin(w)[0]/"features.npy",mmap_mode="c")).to(device)
            self.lags=torch.arange(-19,1,device=device)
        if labels:
            self.large_y=np.full(len(self.stock),np.nan,dtype="f4")
            for d in period(self.dates,*CFG["windows"][vintage(w)]["train"]):
                a,b=self.off[d:d+2]
                ret=self.real[a:b,0]
                ok=np.isfinite(ret)&self.mem[a:b]
                self.large_y[a:b][ok]=md.date_rank(ret[ok])
            self.large_y=torch.from_numpy(self.large_y)

    def draw(self,days,rng=None,labels=False,perm=None,hist=True):
        days=np.asarray(days,dtype="i8")
        picks=[]
        wt=[]
        for d in days:
            a,b=self.off[d:d+2]
            if rng is None:
                p=np.arange(b-a)
                weight=np.ones(len(p))
            else:
                pools=[self.rest[d],self.group[d]]
                ix=[rng.choice(v,min(k,len(v)),replace=False) for v,k in zip(pools,(256,224))]
                p=np.concatenate(ix)
                weight=np.concatenate([np.full(len(j),len(v)/max(len(j),1)) for j,v in zip(ix,pools)])
            picks.append(p+a)
            wt.append(weight)
        n=max(map(len,picks))
        ix=np.empty((len(days),n),dtype="i8")
        weights=np.zeros_like(ix,dtype="f4")
        for j,p in enumerate(picks):
            ix[j]=p[0]
            ix[j,:len(p)]=p
            weights[j,:len(p)]=wt[j]
        indices=torch.from_numpy(ix)
        def cast(v):
            return torch.as_tensor(v,device=self.device)
        fold=self.fold[indices].to(self.device).long()
        pi=self.prior[days][torch.arange(len(days),device=self.device)[:,None],fold]
        anchors=self.anchor[indices].to(self.device)
        assert torch.isfinite(anchors).all()
        emit=self.emit[indices].to(self.device).float()
        x=self.x[indices].to(self.device).float()
        a=basis(torch.cat([augment(x,emit,pi),anchors[:,:,:2]],-1))
        batch=dict(a=a,e=emit,pi=pi,w=cast(weights),fold=fold,mem=cast(self.mem[ix]),anchors=anchors)
        if hist:
            ds=self.mdays[days]
            st=self.orig_stock[ix]
            assert min(ds)>=19 and st.min()>=0
            batch["h"]=self.history[cast(st)[:,:,None],cast(ds)[:,None,None]+self.lags]
        if labels:
            batch.update(y=self.y[indices].to(self.device),large_y=self.large_y[indices].to(self.device),
                         ret=cast(self.real[ix,0]*100),state=cast(self.reg[(days if perm is None else perm[days])+2]).long())
        return batch

def init(w,s):
    ds=JointData(w,s,labels=True,history=False)
    qt=[]; gt=[]
    train=period(ds.dates,*CFG["windows"][w]["train"])
    for d in train:
        batch=ds.draw([d],labels=True,hist=False)
        xx=batch["a"][0]
        for j,key in enumerate(("y","large_y")):
            y=batch[key][0]
            ok=y.isfinite()
            x=xx[ok]
            x=x-x.mean(0)
            if len(qt)<=j:
                qt.append(torch.zeros(x.shape[1],x.shape[1],device=ds.device,dtype=torch.float64))
                gt.append(torch.zeros(x.shape[1],device=ds.device,dtype=torch.float64))
            if len(x)>1:
                qt[j]+=x.T@x/len(x)
                gt[j]+=x.T@y[ok]/len(x)
    mat=[q/len(train) for q in qt]
    rhs=[g/len(train) for g in gt]
    eye=torch.eye(len(rhs[0]),device=ds.device,dtype=torch.float64)
    global_coef=torch.linalg.solve(mat[0]+.10*eye,rhs[0])
    local_coef=torch.linalg.solve(mat[1]+.35*eye,rhs[1]-mat[1]@global_coef)
    out=HERE/f"cache/{w}/{s}"
    torch.save(torch.stack([global_coef,local_coef]).cpu().float(),out/"ridge.pt")

if __name__=="__main__":
    torch.set_num_threads(1)
    w,s=sys.argv[2],int(sys.argv[3])
    if sys.argv[1]=="cache":
        cache(w,s)
    else:
        init(w,s)
