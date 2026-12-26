"""Export a daily FactorVAE cross section from a saved model and prepared Alpha158 data."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiment import CFG, ROOT, YEARS
from model import FactorVAE


@torch.inference_mode()
def score_session(panel, checkpoint, split_file, date, device="cpu"):
    """Score the full eligible market once, then attach trading-pool membership."""
    dates = np.load(panel/"calendar.npy",allow_pickle=False)
    label = np.datetime64(date,"D")
    day = dates.searchsorted(label)
    if day<19 or day>=len(dates) or dates[day]!=label:
        raise ValueError("Need a signal date and 19 preceding sessions on the panel calendar")
    split = json.loads(split_file.read_text())
    if not split["trading_signal_start"] <= str(label) <= split["splits"]["test"][1]:
        raise ValueError("Signal outside this model's documented deployment window")
    eligible = np.load(panel/"eligible.npy",mmap_mode="r")[:,day]
    ids = np.flatnonzero(eligible)
    if len(ids)<2:
        raise ValueError("The model requires a market cross section")
    x = np.load(panel/"raw.npy",mmap_mode="r")[ids,day-19:day+1]
    stats = np.asarray(split["scaler"],dtype="f4")
    x = np.where(np.isfinite(x),np.clip((x-stats[:,0])/stats[:,1],-3,3),0)
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    model = FactorVAE(**saved["config"]["model"]).to(device).eval()
    model.load_state_dict(saved["weights"])
    mask = torch.ones((1,len(ids)),dtype=torch.bool,device=device)
    mu, sigma = model(torch.from_numpy(x[None]).to(device),mask)
    mu, sigma = (mu[0]/100).cpu().numpy(), (sigma[0]/100).cpu().numpy()
    if not np.isfinite(mu).all() or not (np.isfinite(sigma) & (sigma>0)).all():
        raise FloatingPointError("Invalid FactorVAE prior")
    ticker = np.load(panel/"tickers.npy",allow_pickle=False)[ids]
    member = np.load(panel/"csi300.npy",mmap_mode="r")[ids,day]
    return pd.DataFrame({"date":str(label),"symbol":ticker,"score":mu,"risk":sigma,"csi300":member})


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("date")
    cli.add_argument("--year",type=int,choices=YEARS,required=True)
    cli.add_argument("--seed",type=int,choices=CFG["seeds"],required=True)
    cli.add_argument("--panel",type=Path,default=ROOT/"artifacts/panel")
    cli.add_argument("--runs",type=Path,default=ROOT/"artifacts/runs")
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    vintage = args.runs/str(args.year)
    score_session(args.panel,vintage/str(args.seed)/"best.pt",vintage/"split.json",args.date).to_csv(args.output,index=False)
