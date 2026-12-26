"""Five FactorVAE seeds fitted once on an eight-year / one-year / two-year split."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import subprocess
import sys

import numpy as np

from experiment import CFG, END, PROVIDER, ROOT, UPSTREAM, digest, save_json

SPLITS = dict(train=("2015-11-13","2023-11-12"), valid=("2023-11-13","2024-11-12"),
              test=("2024-11-13",END))
EDITION = 2024
CACHE = ROOT/"artifacts/long_window"
PANEL = CACHE/"panel"
RUNS = CACHE/"runs"
WARMUP = "2015-08-03"


def fit(seed, device, smoke):
    import torch
    from train_annual import AnnualPanel
    from train import train

    torch.set_num_threads(2)
    fold = (CACHE/("smoke_"+device) if smoke else RUNS)/str(EDITION)
    dest = fold/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        panel = AnnualPanel(PANEL,EDITION,device,splits=SPLITS,include_prior=True)
        days = {key:dict(first=str(panel.calendar[ids[0]]),last=str(panel.calendar[ids[-1]]),
                         last_label=str(panel.calendar[ids[-1]+2]),count=len(ids))
                for key,ids in panel.days.items()}
        if not days["train"]["last_label"] < days["valid"]["first"] <= days["valid"]["last_label"] < days["test"]["first"]:
            raise ValueError("Long-window labels cross the split boundaries")
        description = dict(year=EDITION,splits=SPLITS,days=days,scaler=panel.stats,
                           trading_signal_start=str(panel.calendar[panel.signal_days[0]]),device=device,smoke=smoke)
        with (fold/"split.lock").open("a") as meta_lock:
            fcntl.flock(meta_lock,fcntl.LOCK_EX)
            split_file = fold/"split.json"
            if split_file.exists():
                if json.dumps(json.loads(split_file.read_text()),sort_keys=True)!=json.dumps(description,sort_keys=True):
                    raise ValueError("Long-window split or normalization differs")
            else:
                save_json(split_file,description)
        config = dict(CFG,epochs=1) if smoke else CFG
        names = [ROOT/"train_long_window.py",ROOT/"train_annual.py",ROOT/"experiment.py",
                 UPSTREAM/"train.py",UPSTREAM/"panel.py",UPSTREAM/"model.py",UPSTREAM/"upstream/module.py",PANEL/"manifest.json"]
        identity = hashlib.sha256(json.dumps([description,config,seed,[digest(f) for f in names]],sort_keys=True).encode()).hexdigest()
        done = dest/"scores.json"
        if done.exists():
            if json.loads(done.read_text())["identity"]!=identity:
                raise ValueError(f"Different training identity for seed {seed}")
            return
        if smoke:
            panel.days = {key:ids[:3] for key,ids in panel.days.items()}
            panel.signal_days = np.arange(panel.days["test"][0]-1,panel.days["test"][-1]+1)
        print("Training",seed,device,days,flush=True)
        train(seed,config,device,panel,dest,identity)


def schedule(workers):
    CACHE.mkdir(parents=True,exist_ok=True)
    with (CACHE/"queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)

        def worker(seed):
            with (CACHE/f"seed_{seed}.log").open("a") as log:
                subprocess.run([sys.executable,"-u",str(ROOT/"train_long_window.py"),"--seed",str(seed)],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            print("COMPLETED",seed,flush=True)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(worker,CFG["seeds"]))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--prepare",action="store_true")
    cli.add_argument("--provider",type=type(PROVIDER),default=PROVIDER)
    cli.add_argument("--seed",type=int,choices=CFG["seeds"])
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--workers",type=int,default=5)
    args = cli.parse_args()
    if args.prepare:
        from prepare_annual import prepare
        prepare(args.provider,PANEL,WARMUP)
    elif args.seed is not None:
        fit(args.seed,args.device,args.smoke)
    else:
        schedule(args.workers)
