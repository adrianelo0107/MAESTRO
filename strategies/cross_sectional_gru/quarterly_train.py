"""Quarterly full refits with separate chronological validation and label purges."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from train import FinancialGRU, atomic_pt, batches, digest, validate
from windows import CFG, ROOT, Windows


QUARTERS = pd.period_range("2024Q1", "2026Q4", freq="Q")


def training_dates(data, quarter):
    boundary = quarter.start_time
    first = (boundary - pd.DateOffset(years=5)).strftime("%Y-%m-%d")
    stop = np.searchsorted(data.dates, boundary.strftime("%Y-%m-%d"))
    days = np.arange(np.searchsorted(data.dates, first), stop - max(CFG["horizons"]) - 1)
    if not len(days) or days[-1] + 1 + max(CFG["horizons"]) != stop - 1:
        raise ValueError("Calendar does not cover the label cutoff")
    middle = (boundary - pd.DateOffset(months=6)).strftime("%Y-%m-%d")
    val_start = np.searchsorted(data.dates, middle)
    horizon_gap = 1 + max(CFG["horizons"])
    fit_days = days[days + horizon_gap < val_start]
    valid_days = days[days >= val_start]
    if fit_days[-1] + horizon_gap >= valid_days[0] or valid_days[-1] + horizon_gap >= stop:
        raise ValueError("Label leakage across a split")
    return days, fit_days, valid_days


def train_phase(data, days, valid_days, epochs, quarter, dest, signature, device):
    selecting = len(valid_days) > 0
    phase = "select" if selecting else "refit"
    torch.manual_seed(CFG["seed"])
    model = FinancialGRU(SimpleNamespace(input_dim=len(CFG["features"]), embedding_dim=CFG["hidden"],
                                         gru_layers=CFG["layers"]), len(CFG["horizons"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["learning_rate"])
    checkpoint = dest / f"{phase}_last.pt"
    start, best_epoch, best_ic = 0, 0, -np.inf
    history = []
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location=device)
        if ck["signature"] != signature:
            raise ValueError("Partial fit has different inputs or protocol")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler, start = ck["scaler"], ck["epoch"]
        history, best_epoch, best_ic = ck["history"], ck["best_epoch"], ck["best_ic"]
    else:
        scaler = data.scaler(days)
    training = batches(data, days, scaler, device)
    validation = batches(data, valid_days, scaler, device) if selecting else []
    if len(training) != len(days):
        raise ValueError("A training date has no usable labels")
    print(quarter, phase, len(days), data.dates[days[0]], data.dates[days[-1]], "ready", flush=True)
    for epoch in range(start, epochs):
        if selecting and epoch - best_epoch >= CFG["patience"]:
            break
        tic = time.monotonic()
        model.train()
        total = torch.zeros((), device=device)
        for i in np.random.default_rng(CFG["seed"] + epoch).permutation(len(training)):
            x, y, mask = training[i]
            opt.zero_grad(set_to_none=True)
            loss = ((model(x) - y).square() * mask).sum() / mask.sum()
            loss.backward()
            opt.step()
            total += loss.detach()
        mse = float(total.item() / len(training))
        if not np.isfinite(mse):
            raise ValueError("Nonfinite training loss")
        record = dict(epoch=epoch+1, mse=mse)
        if selecting:
            ic = validate(model, validation)
            score = float(np.mean(ic))
            if not np.isfinite(ic).all():
                raise ValueError("Nonfinite validation IC")
            if score > best_ic:
                best_ic, best_epoch = score, epoch + 1
            record.update(mean_ic=score, ic=ic)
        history.append(record)
        atomic_pt(dict(signature=signature, optimizer=opt.state_dict(), model=model.state_dict(),
                       scaler=scaler, epoch=epoch+1, best_epoch=best_epoch, best_ic=best_ic,
                       history=history), checkpoint)
        print(quarter, phase, epoch+1, epochs, f"mse={mse:.7f} best={best_epoch} seconds={time.monotonic()-tic:.1f}", flush=True)
    with torch.no_grad():
        if not torch.isfinite(model(training[-1][0])).all():
            raise ValueError("Model inference produced nonfinite scores")
    if selecting:
        selection = dict(signature=signature, best_epoch=best_epoch, best_ic=best_ic, history=history)
        temp = dest / "selection.tmp"
        temp.write_text(json.dumps(selection))
        temp.replace(dest / "selection.json")
        return
    weights = dest / "weights.npz"
    temp = dest / "weights.tmp.npz"
    np.savez_compressed(temp, **{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()},
                        scaler=scaler, horizons=CFG["horizons"], features=CFG["features"], lookback=CFG["lookback"])
    temp.replace(weights)


def fit(data, quarter, output, panel_sha, device, smoke=False):
    days, fit_days, valid_days = training_dates(data, quarter)
    if smoke:
        days, fit_days, valid_days = days[:2], fit_days[:2], valid_days[:2]
    dest = output / str(quarter)
    dest.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256("".join([str(quarter), str(smoke), panel_sha,
        *(digest(ROOT / f) for f in ("quarterly_train.py", "train.py", "windows.py", "experiment.json",
                                      "upstream/code/factorgcl/models/gru.py"))]).encode()).hexdigest()
    complete = dest / "complete.json"
    if complete.exists():
        info = json.loads(complete.read_text())
        if info["signature"] != signature or digest(dest / "weights.npz") != info["weights_sha256"]:
            raise ValueError("Completed model identity mismatch")
        return
    selected = dest / "selection.json"
    if not selected.exists():
        train_phase(data, fit_days, valid_days, 1 if smoke else CFG["epochs"], quarter, dest, signature, device)
    selection = json.loads(selected.read_text())
    if selection["signature"] != signature:
        raise ValueError("Validation selection belongs to another run")
    best = selection["best_epoch"]
    train_phase(data, days, [], best, quarter, dest, signature, device)
    horizon_gap = 1 + max(CFG["horizons"])
    info = dict(quarter=str(quarter), select_train_first=data.dates[fit_days[0]], select_train_last=data.dates[fit_days[-1]],
                select_last_label=data.dates[fit_days[-1]+horizon_gap], val_first=data.dates[valid_days[0]],
                val_last=data.dates[valid_days[-1]], val_last_label=data.dates[valid_days[-1]+horizon_gap],
                val_days=len(valid_days), train_first=data.dates[days[0]], train_last=data.dates[days[-1]],
                last_label=data.dates[days[-1]+horizon_gap], train_days=len(days), epochs=best,
                selection_epochs=len(selection["history"]), best_ic=selection["best_ic"], seed=CFG["seed"],
                signature=signature, panel_sha256=panel_sha, weights_sha256=digest(dest / "weights.npz"))
    temp = dest / "complete.tmp"
    temp.write_text(json.dumps(info, indent=2))
    temp.replace(complete)
    print("COMPLETE", quarter, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("quarters", nargs="+", choices=[str(q) for q in QUARTERS])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with (args.output / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signature = digest(args.panel)
        with np.load(args.panel, allow_pickle=False) as archive:
            data = Windows(archive, "all_a")
        for label in args.quarters:
            quarter = pd.Period(label, freq="Q")
            if pd.Timestamp(str(data.dates[-1])) < quarter.start_time - pd.Timedelta(days=10):
                raise ValueError("Panel ends before the previous quarter closes")
            fit(data, quarter, args.output, signature, torch.device(args.device), args.smoke)
