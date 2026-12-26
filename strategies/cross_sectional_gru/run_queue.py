"""Run the two integration probes followed by three serial GPU fits."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(panel):
    os.chdir(ROOT)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    with (out / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads((ROOT / "artifacts/source.json").read_text())
        for name, checksum in manifest.items():
            if sha(ROOT / name) != checksum:
                raise ValueError(f"Source checksum mismatch: {name}")
        if sha(panel) != json.loads((ROOT/"artifacts/panel.json").read_text())["panel_sha256"]:
            raise ValueError("Panel checksum mismatch")
        stages = [("smoke_cpu","csi300","cpu"), ("smoke_cuda","csi300","cuda")]
        stages += [("models", pool, "cuda") for pool in ("csi300","csi800","all_a")]
        for stage, pool, device in stages:
            target = out / stage
            completion = target / pool / "complete.json"
            if completion.exists():
                meta = json.loads(completion.read_text())
                keys = [pool, str(stage.startswith("smoke")),
                        json.loads((ROOT/"artifacts/panel.json").read_text())["panel_sha256"]]
                keys.extend(manifest[name] for name in ("train.py","windows.py","experiment.json",
                                                        "upstream/code/factorgcl/models/gru.py"))
                expected = hashlib.sha256("".join(keys).encode()).hexdigest()
                if meta["signature"] != expected:
                    raise ValueError(f"{completion} is from a different experiment")
                if all((completion.parent / name).is_file() for name in
                       ("best.pt","inference.npz","scores.parquet","prediction_metrics.json")):
                    continue
            print("Starting", stage, pool, flush=True)
            command = [sys.executable, "-u", "train.py", "--pool",pool,"--device",device,
                       "--panel",str(panel),"--output",str(target)]
            if stage.startswith("smoke"):
                command.append("--smoke")
            with (out / f"{stage}_{pool}.log").open("a", buffering=1) as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run([sys.executable, "-u", "finalize_scores.py", "--panel", str(panel),
                        "csi300", "csi800", "all_a"], check=True)
        print("Training queue complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    main(parser.parse_args().panel)

