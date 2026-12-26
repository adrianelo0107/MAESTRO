"""Annual walk-forward fitting with separate last-year validation for each objective."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from execution import CASH
from policy import Panel, Trials, batch_update
from prepare import GROUPS, LOOKBACK
from replay import run, stats


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


def main(args):
    panel = Panel(args.cache)
    year,mode = args.year,args.mode
    torch.set_num_threads(1)
    seed = 2301+year+args.seed_offset
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Trials().to(args.device)
    opt = torch.optim.RMSprop(net.parameters(),lr=.0006,eps=1e-5)
    days = np.flatnonzero((panel.dates>=f"{year-6}-01")&(panel.dates<f"{year-1}-01"))
    anchors = days[:-(LOOKBACK+1)]
    assert panel.dates[anchors[-1]+LOOKBACK+1] == panel.dates[days[-1]]
    if args.smoke:
        before = net.actor.weight.detach().clone()
        loss,reward = batch_update(net,opt,panel,anchors[:4],np.arange(4),mode)
        assert not torch.equal(before,net.actor.weight) and np.isfinite(loss)
        curve,fixed,orders,_ = run(panel,panel.dates[days[-15]],panel.dates[days[-1]],
                                   {year-2:net},mode,record=True)
        repeated = run(panel,curve.date.iloc[0],curve.date.iloc[-1],{},mode,fixed=fixed)[0]
        np.testing.assert_allclose(curve.nav,repeated.nav,rtol=0,atol=0)
        assert (orders.shares % 100 == 0).all() and (curve.nav > 0).all()
        print("smoke",args.device,mode,loss,reward,len(curve),len(orders))
        return
    dest = args.out / str(year) / mode
    dest.mkdir(parents=True,exist_ok=True)
    info = dict(year=year,mode=mode,seed=seed,updates=args.updates,batch=args.batch,
                train_first=panel.dates[days[0]],train_last=panel.dates[days[-1]],
                val_year=year-1,entity="five equal subaccounts",initial_cash=CASH,
                torch_version=str(torch.__version__),source=json.loads((args.cache/"source.json").read_text()))
    best = -np.inf
    history = []
    first = 1
    resume = dest/"resume.pt"
    if resume.exists():
        state = torch.load(resume,map_location=args.device)
        if state["info"]!=info:
            raise ValueError("Checkpoint settings changed")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        torch.set_rng_state(state["torch"].cpu())
        if args.device.startswith("cuda"):
            torch.cuda.set_rng_state(state["cuda"].cpu())
        rng.bit_generator.state = state["numpy"]
        history,best,first = state["history"],state["best"],state["step"]+1
    start = time.monotonic()
    for step in range(first,args.updates+1):
        net.train()
        sampled = rng.choice(anchors,size=args.batch)
        groups = rng.integers(0,GROUPS,size=args.batch)
        loss,reward = batch_update(net,opt,panel,sampled,groups,mode)
        if step % 10 == 0:
            print(year,mode,step,round(loss,3),round(reward,3),round(time.monotonic()-start,1),flush=True)
        if step % 40 == 0 or step == args.updates:
            net.eval()
            valid = run(panel,f"{year-1}-01-01",f"{year-1}-12-31",{year-1:net},mode)[0]
            metrics = stats(valid)
            history.append(dict(step=step,first=valid.date.iloc[0],last=valid.date.iloc[-1],**metrics))
            if metrics["SR"] > best:
                best = metrics["SR"]
                weights = {name: value.detach().cpu() for name,value in net.state_dict().items()}
                save(dict(model=weights,step=step,info=info),dest/"best.pt")
            save(dict(model=net.state_dict(),opt=opt.state_dict(),step=step,history=history,best=best,
                      info=info,torch=torch.get_rng_state(),numpy=rng.bit_generator.state,
                      cuda=torch.cuda.get_rng_state() if args.device.startswith("cuda") else None),resume)
            (dest/"validation.json").write_text(json.dumps(history,indent=2))
            print("validation",year,mode,history[-1],flush=True)
    (dest/"complete.json").write_text(json.dumps(info | {"best_SR":best},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("year",type=int,choices=[2024,2025,2026])
    p.add_argument("mode",choices=["ls","long"])
    p.add_argument("--device",default="cuda")
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path,default=Path("models"))
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--updates",type=int,default=160)
    p.add_argument("--seed-offset",type=int,default=0)
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())
