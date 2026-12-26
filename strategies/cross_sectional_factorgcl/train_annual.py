"""Annual FactorGCL fit on full Shanghai/Shenzhen daily graphs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import time

import numpy as np
import torch
import torch.nn.functional as F

from industry import Industry, ROOT

GRU = ROOT.parent / "cross_sectional_gru"
sys.path.insert(0,str(GRU))
from windows import CFG, Windows
sys.path.insert(0,str(ROOT/"upstream/code"))
from factorgcl.config import ModelConfig, TrainingConfig
from factorgcl.models import make_model
from factorgcl.models.temporal_contrastive import compute_losses


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def date_split(dates, first, last):
    ix = np.flatnonzero((dates >= f"{first}-01-01") & (dates <= f"{last}-12-31"))
    return ix[:-(1+max(CFG["horizons"]))]


def day_batch(data, industries, day, scale, device, future, smoke):
    ix = np.flatnonzero(data.eligible[day])
    if smoke:
        ix = ix[:96]
    x = data.inputs(day,ix,scale)
    y, _ = data.targets(day,ix)
    to_device = lambda a: torch.from_numpy(a).to(device)
    batch = SimpleNamespace(x=to_device(x), target=to_device(np.nan_to_num(y)),
                            label_mask=to_device(np.isfinite(y)), sectors=to_device(industries[day,ix]))
    if future:
        values = data.x[day+1:day+21,ix].transpose(1,0,2).copy()
        valid = np.isfinite(values[:,:,4])
        counts = valid.sum(1)
        volume = np.nansum(values[:,:,4],axis=1,dtype=np.float64) / np.maximum(1,counts)
        ready = (counts>=16) & valid[:,-1]
        # Future encoder uses its own end close and mean volume. It only enters the training loss.
        values[:,:,:4] /= np.where(ready,values[:,-1,3],1)[:,None,None]
        values[:,:,4] /= np.where(ready,volume,1)[:,None]
        values = np.nan_to_num(np.clip(values,*scale))
        values[~ready] = 0
        batch.future = to_device(np.ascontiguousarray(values))
        batch.cl_mask = to_device(ready)
    return batch


def incidence(sectors, count):
    # The last column is discarded so an unknown stock has no prior edge.
    columns = torch.where(sectors >= 0, sectors, count).long()
    return F.one_hot(columns, count+1)[:,:count].to(torch.float32)


@torch.no_grad()
def validate(model, days, count):
    model.eval()
    values = []
    for batch in days:
        mask = batch.label_mask
        p = model.predict(batch.x,incidence(batch.sectors,count))
        n = mask.sum(0).clamp_min(1)
        a = (p - (p*mask).sum(0)/n)*mask
        b = (batch.target - batch.target.sum(0)/n)*mask
        den = (a.square().sum(0)*b.square().sum(0)).sqrt()
        values.append(torch.where(den>1e-10,(a*b).sum(0)/den,float("nan")))
    return torch.stack(values).nanmean(0).cpu().tolist()


def fit(data, ind, codes, year, folder, device, identity, smoke, model_cfg, training):
    train = date_split(data.dates,year-6,year-2)
    val = date_split(data.dates,year-1,year-1)
    if smoke:
        train, val = train[:2], val[:2]
    if not (data.dates[train[-1]+21]<data.dates[val[0]] and data.dates[val[-1]+21]<f"{year}-01-01"):
        raise ValueError("Overlapping outcomes")
    folder.mkdir(exist_ok=True,parents=True)
    signature = hashlib.sha256(f"{identity}:{year}:{device}:{smoke}".encode()).hexdigest()
    done = folder/"complete.json"
    if done.exists():
        info = json.loads(done.read_text())
        if info["signature"] != signature or digest(folder/"weights.npz")!=info["weights_sha256"]:
            raise ValueError("Completed fit differs from requested run")
        return
    torch.manual_seed(CFG["seed"])
    model = make_model(model_cfg,len(CFG["horizons"])).to(device)
    opt = torch.optim.Adam(model.parameters(),lr=CFG["learning_rate"])
    checkpoint = folder/"last.pt"
    best_ic, best_epoch, history, best_weights = -float("inf"), 0, [], None
    if checkpoint.exists():
        state = torch.load(checkpoint,map_location=device,weights_only=False)
        if state["signature"]!=signature:
            raise ValueError("Checkpoint inputs changed")
        best_ic,best_epoch,history,best_weights,scale = (state[k] for k in ("best_ic","best_epoch","history","best_weights","scale"))
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
    else:
        scale = data.scaler(train)
    batches = [day_batch(data,ind,d,scale,device,True,smoke) for d in train]
    valid = [day_batch(data,ind,d,scale,device,False,smoke) for d in val]
    print(year,"ready",len(batches),len(valid),flush=True)
    for epoch in range(len(history),1 if smoke else CFG["epochs"]):
        if epoch-best_epoch>=CFG["patience"]:
            break
        model.train()
        totals = torch.zeros(2,device=device)
        tic=time.monotonic()
        for i in np.random.default_rng(CFG["seed"]+epoch).permutation(len(train)):
            b = batches[i]
            b.beta = incidence(b.sectors,len(codes))
            opt.zero_grad(set_to_none=True)
            pred = model.forward_history(b.x,b.beta)
            losses = compute_losses(model,pred,b,training)
            losses["total"].backward()
            opt.step()
            totals += torch.stack([losses["mse"].detach(),losses["cl"].detach()])
            del b.beta
        mse, cl = (totals/len(batches)).tolist()
        ic = validate(model,valid,len(codes))
        score = float(np.mean(ic))
        if not np.isfinite([mse,cl,*ic]).all() or cl<=0:
            raise ValueError("Invalid supervised/contrastive loss or validation IC")
        if score>best_ic:
            best_ic,best_epoch=score,epoch+1
            best_weights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        history.append(dict(epoch=epoch+1,mse=mse,contrastive_loss=cl,ic=ic,mean_ic=score))
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(signature=signature,model=model.state_dict(),optimizer=opt.state_dict(),scale=scale,
                        history=history,best_weights=best_weights,best_ic=best_ic,best_epoch=best_epoch),tmp)
        tmp.replace(checkpoint)
        print(year,epoch+1,"best",best_epoch,"mse",round(mse,5),"CL",round(cl,5),"seconds",round(time.monotonic()-tic,1),flush=True)
    weights = folder/"weights.npz"
    tmp = folder/"weights.tmp.npz"
    np.savez_compressed(tmp,**{k:v.cpu().numpy() for k,v in best_weights.items()},scaler=scale,
                        horizons=CFG["horizons"],features=CFG["features"],industry_codes=codes,lookback=CFG["lookback"])
    tmp.replace(weights)
    selection = folder/"selection.json"
    selection.write_text(json.dumps(history,indent=2))
    info=dict(year=year,signature=signature,seed=CFG["seed"],training_pool="all_a",best_epoch=best_epoch,
              epochs=len(history),best_validation_ic=best_ic,train_first=data.dates[train[0]],
              train_last=data.dates[train[-1]],train_last_label=data.dates[train[-1]+21],train_days=len(train),
              validation_first=data.dates[val[0]],validation_last=data.dates[val[-1]],
              validation_last_label=data.dates[val[-1]+21],validation_days=len(val),smoke=smoke,
              weights_sha256=digest(weights),selection_sha256=digest(selection),data_identity=identity)
    tmp=done.with_suffix(".tmp")
    tmp.write_text(json.dumps(info,indent=2))
    tmp.replace(done)


if __name__=="__main__":
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--device",default="cuda",choices=["cuda","cpu"])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    with (args.output/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        src=[Path(__file__),ROOT/"industry.py",ROOT/"industry_events.csv",GRU/"windows.py",GRU/"experiment.json",
             *sorted((ROOT/"upstream/code/factorgcl").rglob("*.py"))]
        hashes={p.name if p==args.panel else str(p.relative_to(ROOT.parent)):digest(p) for p in src}
        hashes["panel"]=digest(args.panel)
        (args.output/"inputs.json").write_text(json.dumps(hashes,indent=2))
        identity=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
        with np.load(args.panel,allow_pickle=False) as archive:
            data=Windows(archive,"all_a")
        industry=Industry()
        ind=industry.panel(data.dates,data.stocks)
        model_cfg=ModelConfig(input_dim=len(CFG["features"]),prior_factors=len(industry.codes))
        for year in ([2024] if args.smoke else [2024,2025,2026]):
            fit(data,ind,industry.codes,year,args.output/str(year),args.device,identity,args.smoke,model_cfg,TrainingConfig())
