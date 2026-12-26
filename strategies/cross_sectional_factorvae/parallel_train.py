"""Evaluate independent seed checkpoints concurrently, using the serial run identity."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from experiment import CFG, ROOT, UPSTREAM, YEARS, digest, save_json, splits_for


def fit_seed(year, seed):
    import torch
    from train_annual import AnnualPanel
    from train import train

    torch.set_num_threads(2)
    artifact = ROOT/"artifacts"
    folder = artifact/"runs"/str(year)
    dest = folder/str(seed)
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        panel = AnnualPanel(artifact/"panel",year,"cuda")
        description = dict(year=year,splits=splits_for(year),scaler=panel.stats,
                           trading_signal_start=str(panel.calendar[panel.signal_days[0]]),device="cuda",
                           days={key:dict(first=str(panel.calendar[ids[0]]),last=str(panel.calendar[ids[-1]]),
                                          last_label=str(panel.calendar[ids[-1]+2]),count=len(ids))
                                 for key,ids in panel.days.items()},smoke=False)
        with (folder/"split.lock").open("a") as metadata_lock:
            fcntl.flock(metadata_lock,fcntl.LOCK_EX)
            metadata = folder/"split.json"
            if metadata.exists():
                if json.dumps(json.loads(metadata.read_text()),sort_keys=True)!=json.dumps(description,sort_keys=True):
                    raise ValueError("Annual split or scaling changed")
            else:
                save_json(metadata,description)
        expected = {name:digest(path) for name,path in
                    [("panel",artifact/"panel/manifest.json"),("runner",ROOT/"train_annual.py"),
                     ("experiment",ROOT/"experiment.py"),("model",UPSTREAM/"model.py"),
                     ("trainer",UPSTREAM/"train.py"),("batching",UPSTREAM/"panel.py"),
                     ("layers",UPSTREAM/"upstream/module.py")]}
        signature = hashlib.sha256(json.dumps([description,CFG,seed,expected],sort_keys=True).encode()).hexdigest()
        done = dest/"scores.json"
        if done.exists():
            if json.loads(done.read_text())["identity"]!=signature:
                raise ValueError("Completed checkpoint has different inputs")
        else:
            print("Training year",year,"seed",seed,flush=True)
            train(seed,CFG,"cuda",panel,dest,signature)
        print("FINISHED",year,seed,flush=True)


def schedule(year, workers):
    folder = ROOT/"artifacts/runs"/str(year)
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        todo = [seed for seed in CFG["seeds"] if not (folder/str(seed)/"scores.json").is_file()]

        def subprocess_fit(seed):
            with (folder/f"seed_{seed}.log").open("a") as log:
                subprocess.run([sys.executable,"-u",str(Path(__file__)),str(year),"--seed",str(seed)],
                               stdout=log,stderr=subprocess.STDOUT,check=True)
            print("FINISHED parallel",year,seed,flush=True)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(subprocess_fit,todo))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("years",type=int,nargs="+",choices=YEARS)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--seed",type=int,choices=CFG["seeds"])
    args = parser.parse_args()
    for year in args.years:
        if args.seed is None:
            schedule(year,args.workers)
        else:
            fit_seed(year,args.seed)
