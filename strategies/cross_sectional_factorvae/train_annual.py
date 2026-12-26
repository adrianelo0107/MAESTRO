"""Fit five independent models per year with the original FactorVAE trainer."""
import argparse
import fcntl
import hashlib
import json

import numpy as np
import torch

from experiment import CFG, ROOT, UPSTREAM, YEARS, digest, save_json, splits_for
from panel import Panel
from train import train


class AnnualPanel(Panel):
    """Retain original batching and one-day target, with per-year robust scaling."""

    def __init__(self, path, year, device, *, splits=None, include_prior=None):
        self.device = torch.device(device)
        self.calendar = np.load(path/"calendar.npy")
        self.tickers = np.load(path/"tickers.npy")
        self.labels = np.load(path/"label.npy")
        self.csi300 = np.load(path/"csi300.npy")
        self.eligible = np.load(path/"eligible.npy")
        self.ids = [np.flatnonzero(column) for column in self.eligible.T]
        self.offset = torch.arange(-19,1,device=device)
        periods = splits_for(year) if splits is None else splits
        ranges = {key:np.flatnonzero((self.calendar>=np.datetime64(start)) & (self.calendar<=np.datetime64(end)))
                  for key,(start,end) in periods.items()}
        self.days = {key:indices[:-2] for key,indices in ranges.items()}
        if self.days["train"][-1]+2 >= self.days["valid"][0] or self.days["valid"][-1]+2 >= ranges["test"][0]:
            raise ValueError("A label overlaps another period")
        include_prior = year==YEARS[0] if include_prior is None else include_prior
        start = ranges["test"][0] - include_prior
        self.signal_days = np.arange(start,ranges["test"][-1]+1)
        # The source uses trade days from the entire training window for feature
        # scaling; the final two sessions are excluded from labelled fitting.
        trade = np.load(path/"trade.npy",mmap_mode="r")
        train_mask = trade & np.isin(np.arange(len(self.calendar)),ranges["train"])[None,:]
        raw = np.load(path/"raw.npy",mmap_mode="r")
        normalized = np.empty_like(raw, subok=False)
        stats = []
        for col in range(raw.shape[2]):
            feature = raw[:,:,col]
            rows = feature[train_mask]
            rows = rows[np.isfinite(rows)]
            center = float(np.median(rows))
            scale = float((np.median(np.abs(rows-center))+1e-12)*1.4826)
            if not np.isfinite([center,scale]).all() or scale <= 0:
                raise ValueError(f"Invalid normalizer: {col}")
            target = normalized[:,:,col]
            np.subtract(feature, center, out=target)
            np.divide(target, scale, out=target)
            np.clip(target,-3,3,out=target)
            target[~np.isfinite(feature)] = 0.
            stats.append([center,scale])
        self.features = torch.from_numpy(normalized).to(device)
        self.stats = stats


def run(year, device, smoke):
    root = ROOT/"artifacts"
    target = root/("smoke_"+device if smoke else "runs")/str(year)
    target.mkdir(parents=True,exist_ok=True)
    with (target/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        panel = AnnualPanel(root/"panel",year,device)
        description = dict(year=year, splits=splits_for(year), scaler=panel.stats,
                           trading_signal_start=str(panel.calendar[panel.signal_days[0]]), device=device,
                           days={key:dict(first=str(panel.calendar[ids[0]]),last=str(panel.calendar[ids[-1]]),
                                          last_label=str(panel.calendar[ids[-1]+2]),count=len(ids))
                                 for key,ids in panel.days.items()}, smoke=smoke)
        save_json(target/"split.json", description)
        config = dict(CFG, epochs=1) if smoke else CFG
        seeds = CFG["seeds"][:1] if smoke else CFG["seeds"]
        if smoke:
            panel.days = {key:ids[:3] for key,ids in panel.days.items()}
            panel.signal_days = np.arange(panel.days["test"][0]-1,panel.days["test"][-1]+1)
        expected = {name:digest(path) for name,path in
                    [("panel",root/"panel/manifest.json"),("runner",ROOT/"train_annual.py"),
                     ("experiment",ROOT/"experiment.py"),("model",UPSTREAM/"model.py"),
                     ("trainer",UPSTREAM/"train.py"),("batching",UPSTREAM/"panel.py"),
                     ("layers",UPSTREAM/"upstream/module.py")]}
        for seed in seeds:
            dest = target/str(seed)
            dest.mkdir(exist_ok=True)
            signature = hashlib.sha256(json.dumps([description,config,seed,expected],sort_keys=True).encode()).hexdigest()
            done = dest/"scores.json"
            if done.exists():
                if json.loads(done.read_text())["identity"] != signature:
                    raise ValueError(f"Completed checkpoint has different inputs: {year}/{seed}")
            else:
                print("Training year", year, "seed", seed, device, flush=True)
                train(seed,config,device,panel,dest,signature)
            print("FINISHED",year,seed,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("years",type=int,nargs="+",choices=YEARS)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    for year in args.years:
        run(year,args.device,args.smoke)
