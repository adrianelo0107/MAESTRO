"""Run the original GRU trainer for each five-year train / one-year validation split."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCES = ("train.py", "windows.py", "upstream/code/factorgcl/__init__.py",
           "upstream/code/factorgcl/evaluation.py", "upstream/code/factorgcl/models/__init__.py",
           "upstream/code/factorgcl/models/gru.py")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train_year(year, panel, output, *, device="cuda", smoke=False):
    folder = output / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    # The original trainer reads experiment.json next to windows.py. Give each
    # vintage an independent configuration and its own recoverable checkpoints.
    for relative in SOURCES:
        target = folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    config = json.loads((ROOT / "experiment.json").read_text())
    splits = dict(train=[f"{year-6}-01-01", f"{year-2}-12-31"],
                  validation=[f"{year-1}-01-01", f"{year-1}-12-31"],
                  test=[f"{year}-01-01", f"{year}-12-31"])
    config["splits"] = splits
    (folder / "experiment.json").write_text(json.dumps(config, indent=2))
    pool = "csi300" if smoke else "all_a"
    run = folder / "outputs" / pool
    panel_hash = sha(panel)
    signature = hashlib.sha256("".join([
        pool, str(smoke), panel_hash, *(sha(folder / name) for name in
        ("train.py", "windows.py", "experiment.json", "upstream/code/factorgcl/models/gru.py"))
    ]).encode()).hexdigest()
    if not (run / "complete.json").is_file():
        cmd = [sys.executable, "-u", "train.py", "--pool", pool, "--device", device,
               "--panel", str(panel), "--output", "outputs"]
        if smoke:
            cmd.append("--smoke")
        with (folder / "training.log").open("a") as log:
            subprocess.run(cmd, cwd=folder, stdout=log, stderr=subprocess.STDOUT, check=True)
    complete = json.loads((run / "complete.json").read_text())
    history = json.loads((run / "epochs.json").read_text())
    best = max(history, key=lambda r: r["mean_ic"])
    if (complete["signature"] != signature or complete["best_epoch"] != best["epoch"]
            or complete["best_validation_ic"] != best["mean_ic"] or complete["smoke"] != smoke
            or not (run / "scores.parquet").is_file()):
        raise ValueError(f"Invalid selection for {year}")
    with np.load(panel, allow_pickle=False) as archive:
        dates = archive["dates"]
    metadata = {}
    for part, (first, last) in splits.items():
        indices = np.flatnonzero((dates >= first) & (dates <= last))
        if part == "test":
            metadata.update(first_signal=str(dates[indices[0]]), last_signal=str(dates[indices[-1]]))
            continue
        gap = max(config["horizons"]) + 1
        indices = indices[:-gap]
        if smoke:
            indices = indices[:3]
        metadata.update({part+"_first":str(dates[indices[0]]), part+"_last":str(dates[indices[-1]]),
                         part+"_last_label":str(dates[indices[-1]+gap]), part+"_days":len(indices)})
    if not metadata["train_last_label"] < metadata["validation_first"] <= metadata["validation_last_label"] < metadata["first_signal"]:
        raise ValueError("Overlapping labels")
    dest = output / "fits" / str(year)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(run/"inference.npz", dest/"weights.npz")
    shutil.copyfile(run/"epochs.json", dest/"selection.json")
    info = dict(year=year, **metadata, **complete, seed=config["seed"], panel_sha256=panel_hash,
                weights_sha256=sha(dest/"weights.npz"), selection_sha256=sha(dest/"selection.json"))
    tmp = dest / "complete.tmp"
    tmp.write_text(json.dumps(info, indent=2))
    tmp.replace(dest / "complete.json")
    print("Completed", year, "selected epoch", best["epoch"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("full", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for year in ([2024] if args.smoke else [2024, 2025, 2026]):
            train_year(year, (args.full if year == 2026 else args.history).resolve(), output,
                       device=args.device, smoke=args.smoke)
