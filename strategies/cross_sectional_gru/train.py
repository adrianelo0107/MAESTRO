"""Single-fold, full daily cross-section training, using the original FinancialGRU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import time

import numpy as np
import pandas as pd
import torch

from windows import CFG, ROOT, Windows
sys.path.insert(0, str(ROOT / "upstream/code"))
from factorgcl.models.gru import FinancialGRU
from factorgcl.evaluation import aggregate_metrics, daily_metrics


def atomic_pt(obj, dest):
    temp = dest.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(dest)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def batches(data, days, scaler, device):
    result = []
    for d in days:
        ix = np.flatnonzero(data.eligible[d])
        x = data.inputs(d, ix, scaler)
        target, _ = data.targets(d, ix)
        y = torch.from_numpy(target).to(device)
        mask = torch.isfinite(y)
        if len(ix) > 1 and mask.any():
            result.append((torch.from_numpy(x).to(device), y.nan_to_num(), mask))
    if not result:
        raise ValueError("No labeled batches")
    return result


@torch.no_grad()
def validate(model, batches):
    model.eval()
    scores = []
    for x, target, mask in batches:
        p = model(x)
        count = mask.sum(0).clamp_min(1)
        pc = (p - (p * mask).sum(0) / count) * mask
        yc = (target - target.sum(0) / count) * mask
        den = ((pc * pc).sum(0) * (yc * yc).sum(0)).sqrt()
        scores.append(torch.where(den > 1e-10, (pc * yc).sum(0) / den, float("nan")))
    return torch.stack(scores).nanmean(0).cpu().tolist()


@torch.no_grad()
def evaluate(model, data, days, scaler, device, out):
    model.eval()
    rows, predictions = [], []
    for d in days:
        ix = np.flatnonzero(data.eligible[d])
        if not len(ix):
            continue
        p = model(torch.from_numpy(data.inputs(d, ix, scaler)).to(device)).cpu().numpy()
        y, raw = data.targets(d, ix)
        frame = pd.DataFrame({"date": data.dates[d], "symbol": data.stocks[ix]})
        metrics = daily_metrics(data.dates[d], p, y, np.isfinite(y), CFG["horizons"])
        for j, h in enumerate(CFG["horizons"]):
            frame[f"score_{h}"] = p[:, j]
            ok = np.isfinite(y[:, j])
            a, b = pd.Series(p[ok, j]), pd.Series(raw[ok, j])
            metrics[j]["rank_ic"] = a.rank().corr(b.rank()) if len(a) > 1 else np.nan
        predictions.append(frame)
        rows.extend(metrics)
    daily = pd.DataFrame(rows)
    daily.to_csv(out / "daily_metrics.csv", index=False)
    summary = aggregate_metrics(rows)
    for h, group in daily.groupby("horizon"):
        summary[str(h)]["rank_ic"] = float(group.rank_ic.mean())
    (out / "prediction_metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    pd.concat(predictions, ignore_index=True).to_parquet(out / "scores.parquet", index=False, compression="zstd")


def fit(args):
    torch.manual_seed(CFG["seed"])
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    with np.load(args.panel, allow_pickle=False) as archive:
        data = Windows(archive, args.pool)
    parts = {k: data.split(k) for k in CFG["splits"]}
    if args.smoke:
        parts = {k: v[:3] for k, v in parts.items()}
    print("dataset", args.pool, device, {k: [str(data.dates[v[0]]), str(data.dates[v[-1]]), len(v)] for k,v in parts.items()}, flush=True)
    out = Path(args.output) / args.pool
    out.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256("".join([args.pool, str(args.smoke), digest(Path(args.panel)),
        *(digest(ROOT / name) for name in ("train.py","windows.py","experiment.json","upstream/code/factorgcl/models/gru.py"))]).encode()).hexdigest()
    resume = out / "last.pt"
    state = torch.load(resume, map_location="cpu") if resume.exists() else None
    if state and state["signature"] != signature:
        raise RuntimeError("Existing checkpoint has different inputs/config/code")
    scaler = state["scaler"] if state else data.scaler(parts["train"])
    train = batches(data, parts["train"], scaler, device)
    valid = batches(data, parts["validation"], scaler, device)
    model = FinancialGRU(SimpleNamespace(input_dim=len(CFG["features"]), embedding_dim=CFG["hidden"], gru_layers=CFG["layers"]), len(CFG["horizons"])).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["learning_rate"])
    history, best, stale = [], -np.inf, 0
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history, best, stale = state["history"], state["best"], state["stale"]
    print("resident training batches ready", flush=True)
    for epoch in range(len(history), 1 if args.smoke else CFG["epochs"]):
        if stale >= CFG["patience"]:
            break
        tic = time.monotonic()
        model.train()
        total = torch.zeros((), device=device)
        for i in np.random.default_rng(CFG["seed"] + epoch).permutation(len(train)):
            x, target, mask = train[i]
            opt.zero_grad(set_to_none=True)
            loss = ((model(x) - target).square() * mask).sum() / mask.sum()
            loss.backward()
            opt.step()
            total += loss.detach()
        ic = validate(model, valid)
        score, mse = np.mean(ic), float(total.item() / len(train))
        if not np.isfinite([score,mse]).all():
            raise ValueError("Nonfinite loss or validation IC")
        improved = score > best
        if improved:
            best, stale = score, 0
            atomic_pt({"model":model.state_dict(), "scaler":scaler, "epoch":epoch+1, "signature":signature}, out / "best.pt")
        else:
            stale += 1
        record = dict(epoch=epoch+1, mse=mse, val_ic=ic, mean_ic=score, best=best, stale=stale, seconds=round(time.monotonic()-tic,2))
        history.append(record)
        atomic_pt(dict(signature=signature, scaler=scaler, model=model.state_dict(), optimizer=opt.state_dict(),
                       history=history, best=best, stale=stale), resume)
        print(json.dumps(record), flush=True)
    best_ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model"])
    (out / "epochs.json").write_text(json.dumps(history, indent=2))
    np.savez_compressed(out / "inference.npz", **{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()},
                        scaler=scaler, horizons=CFG["horizons"], lookback=CFG["lookback"], features=CFG["features"])
    del train, valid
    evaluate(model, data, parts["test"], scaler, device, out)
    (out / "complete.json").write_text(json.dumps(dict(pool=args.pool, best_epoch=best_ckpt["epoch"],
        best_validation_ic=best, epochs=len(history), signature=signature, device=str(device), smoke=args.smoke,
        torch=torch.__version__, gpu=torch.cuda.get_device_name() if device.type=="cuda" else None), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pool", choices=["all_a","csi300","csi800"], required=True)
    p.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    p.add_argument("--panel", type=Path, default=ROOT/"artifacts/panel.npz")
    p.add_argument("--output", type=Path, default=ROOT/"outputs")
    p.add_argument("--smoke", action="store_true")
    fit(p.parse_args())

