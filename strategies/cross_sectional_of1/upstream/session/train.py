"""Fit prior-only predictors on registered full training periods and freeze validation selection."""
import json
import math
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from data import ROOT,SPEC,period,digest
from dataset import Panel,basis
from network import SessionFactorVAE

def make_model(ds):
    coef=torch.load(ds.dir/"ridge.pt",map_location="cpu",weights_only=True)
    return SessionFactorVAE(ds.x.shape[1],coef).to(ds.device)

@torch.inference_mode()
def predictions(model,ds,days,block=6):
    model.eval()
    for i in range(0,len(days),block):
        group=days[i:i+block]
        x,m,w=ds.batch(group)
        p=model(x,m,w).cpu().numpy()
        for j,d in enumerate(group):
            yield d,p[j,:ds.off[d+1]-ds.off[d]].copy()

def correlation(p,y):
    ok=np.isfinite(y)
    a,b=rankdata(p[ok]),rankdata(y[ok])
    a-=a.mean()
    b-=b.mean()
    return (a@b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-16)

def validate(model,ds,days):
    vals=[]
    for d,p in predictions(model,ds,days):
        a,b=ds.off[d:d+2]
        y=ds.outcomes[a:b,0]
        assert np.isfinite(p).all()
        vals.append(correlation(p,y))
    return float(np.mean(vals))

def save(path,obj):
    tmp=path.with_suffix(".tmp")
    torch.save(obj,tmp)
    os.replace(tmp,path)

def run(w,arm,seed):
    folder=ROOT/f"fits/{w}/{arm}/{seed}"
    folder.mkdir(parents=True,exist_ok=True)
    lock=folder/"lock.json"
    ident={k:digest(ROOT/k) for k in ("protocol.json","train.py","network.py","dataset.py","data.py")}
    if lock.exists():
        assert json.loads(lock.read_text())["source"]==ident
        return
    ds=Panel(w,with_labels=True)
    train=period(ds.dates,*SPEC["train"][w])
    val=period(ds.dates,SPEC["validation"][w],SPEC["validation"][w])
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    model=make_model(ds)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    history=[]
    last=folder/"latest.pt"
    if last.exists():
        ck=torch.load(last,map_location=ds.device,weights_only=False)
        assert ck["source"]==ident
        history=ck["history"]
        model.load_state_dict(ck["weights"])
        optimizer.load_state_dict(ck["optimizer"])
    for ep in range(len(history),12):
        rng=np.random.default_rng([seed,ep,7])
        days=rng.permutation(train)
        lr=.00015+.00085*(1+math.cos(math.pi*ep/11))/2
        optimizer.param_groups[0]["lr"]=lr
        model.train()
        total=0.
        for j in range(0,len(days),8):
            x,m,wgt,target=ds.batch(days[j:j+8],rng,True)
            optimizer.zero_grad(set_to_none=True)
            loss=model.objective(x,m,wgt,target,arm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            total+=float(loss.detach())*len(x)
        score=validate(model,ds,val)
        if not np.isfinite(score+total):
            raise FloatingPointError("unstable training")
        history.append(dict(epoch=ep+1,score=score,loss=total/len(days)))
        save(folder/f"epoch_{ep+1}.pt",model.state_dict())
        save(last,dict(source=ident,weights=model.state_dict(),optimizer=optimizer.state_dict(),history=history))
        print(w,arm,seed,history[-1],flush=True)
    best=sorted(history,key=lambda r:(-r["score"],r["epoch"]))[:2]
    states=[torch.load(folder/f"epoch_{r['epoch']}.pt",map_location="cpu",weights_only=True) for r in best]
    avg={k:(states[0][k]+states[1][k])/2 for k in states[0]}
    save(folder/"best.pt",avg)
    model.load_state_dict(avg)
    v=validate(model,ds,val)
    pd.DataFrame(history).to_csv(folder/"history.csv",index=False)
    lock.write_text(json.dumps(dict(w=w,arm=arm,seed=seed,validation=v,epochs=[r["epoch"] for r in best],
          source=ident,weights=digest(folder/"best.pt"),ridge=digest(ds.dir/"ridge.pt"),data=digest(ds.dir/"ready.json"),
          last_train_exit=str(ds.dates[train[-1]+2]),validation_exit=str(ds.dates[val[-1]+2])),indent=2))

if __name__=="__main__":
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
