"""Fit one prespecified seed, select on 2018, export historical-prior predictions."""

import argparse
from collections import OrderedDict
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from model import FactorVAE
from panel import Panel, predict_days
from prepare import ROOT, save_json


def save_checkpoint(path, obj):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    os.replace(temp, path)


def train(seed, config, device, panel, output, identity):
    torch.manual_seed(seed)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = True
    rng = np.random.default_rng(seed)
    model = FactorVAE(**config["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    latest = output / "latest.pt"
    history, best_epoch, best_score = [], 0, -np.inf
    best_state = None
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=False)
        if state["identity"] != identity:
            raise ValueError("Checkpoint does not match this run")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["cpu_rng"].cpu())
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        history = state["history"]
        best_state, best_score, best_epoch = state["best"]
    batch_size = config["batch_days"]
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        if history and len(history) - best_epoch >= config["patience"]:
            break
        start = time.monotonic()
        model.train()
        train_days = rng.permutation(panel.days["train"])
        stats = torch.zeros(3, device=device)
        for n in range(0, len(train_days), batch_size):
            group = train_days[n : n + batch_size]
            x, mask, y = panel.batch(group, with_labels=True)
            optimizer.zero_grad(set_to_none=True)
            loss, nll, kl = model.objective(x, mask, y, config["gamma"])
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            optimizer.step()
            stats += torch.stack((nll.detach(), kl.detach(), grad.detach())) * len(group)
            if epoch == 1 and n in (0, batch_size * 49):
                print("train", epoch, n + len(group), "/", len(train_days), "dates", flush=True)
        nll, kl, grad = (stats / len(train_days)).cpu().tolist()
        valid = predict_days(model, panel, panel.days["valid"], batch_size)
        score = float(valid.RankIC.mean())
        if not np.isfinite([score, nll, kl, grad]).all():
            raise FloatingPointError("Non-finite training or validation statistic")
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_state = OrderedDict(
                (k, v.detach().cpu().clone()) for k, v in model.state_dict().items()
            )
        entry = dict(
            epoch=epoch,
            nll=nll,
            kl=kl,
            grad_norm=grad,
            valid_rank_ic=score,
            seconds=round(time.monotonic() - start, 2),
        )
        history.append(entry)
        save_checkpoint(
            latest,
            dict(
                identity=identity,
                model=model.state_dict(),
                optimizer=optimizer.state_dict(),
                history=history,
                best=(best_state, best_score, best_epoch),
                rng=rng.bit_generator.state,
                cpu_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
            ),
        )
        pd.DataFrame(history).to_csv(output / "history.csv", index=False)
        print(entry, flush=True)
    model.load_state_dict(best_state)
    save_checkpoint(
        output / "best.pt", dict(weights=best_state, config=config, seed=seed, epoch=best_epoch)
    )
    valid = predict_days(model, panel, panel.days["valid"], batch_size)
    valid.to_csv(output / "valid_daily.csv", index=False)
    test = predict_days(
        model,
        panel,
        panel.signal_days,
        batch_size,
        output / "predictions.npz",
        evaluation_days=panel.days["test"],
    )
    test.to_csv(output / "test_daily.csv", index=False)
    summary = dict(
        seed=seed,
        identity=identity,
        epochs=len(history),
        best_epoch=best_epoch,
        valid_rank_ic=best_score,
        test_days=len(test),
        test_rows=int(test.stocks.sum()),
        rank_ic=float(test.RankIC.mean()),
        rank_icir=float(test.RankIC.mean() / test.RankIC.std()),
    )
    save_json(output / "scores.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    config_file = Path(__file__).with_name("config.json")
    config = json.loads(config_file.read_text())
    if args.seed not in config["seeds"]:
        parser.error("seed is outside the registered experiment")
    dest = ROOT / "runs" / str(args.seed)
    dest.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(
        config_file.read_bytes() + (ROOT / "panel/manifest.json").read_bytes() + str(args.seed).encode()
    ).hexdigest()
    with (dest / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (dest / "scores.json").exists():
            if json.loads((dest / "scores.json").read_text())["identity"] != identity:
                raise ValueError("Result identity mismatch")
            print("Completed", args.seed)
        else:
            train(args.seed, config, args.device, Panel(device=args.device), dest, identity)
