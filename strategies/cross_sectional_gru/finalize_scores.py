"""Publish full-FP32 test scores for the trained checkpoints; avoids TF32 ranking differences near ties."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
import torch

from train import FinancialGRU, evaluate, digest
from windows import CFG, ROOT, Windows


def finalize(panel, pool, out):
    path = out / pool
    completed = json.loads((path / "complete.json").read_text())
    if completed["smoke"]:
        raise ValueError("Expected a completed full training run")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    device=torch.device("cuda")
    ckpt=torch.load(path/"best.pt",map_location=device)
    if ckpt["signature"]!=completed["signature"] or ckpt["epoch"]!=completed["best_epoch"]:
        raise ValueError("Checkpoint identity mismatch")
    with np.load(panel) as archive:
        data=Windows(archive,pool)
    state=FinancialGRU(SimpleNamespace(input_dim=len(CFG["features"]),embedding_dim=CFG["hidden"],
                                       gru_layers=CFG["layers"]),len(CFG["horizons"])).to(device)
    state.load_state_dict(ckpt["model"])
    with tempfile.TemporaryDirectory(dir=path) as temp:
        stage=Path(temp)
        evaluate(state,data,data.split("test"),ckpt["scaler"],device,stage)
        evidence=dict(checkpoint_sha256=digest(path/"best.pt"),fp32=True,cudnn_allow_tf32=False,
                      scores_sha256=digest(stage/"scores.parquet"), device=torch.cuda.get_device_name())
        for name in ("scores.parquet","prediction_metrics.json","daily_metrics.csv"):
            os.replace(stage/name,path/name)
        (stage/"scoring.json").write_text(json.dumps(evidence,indent=2))
        os.replace(stage/"scoring.json",path/"scoring.json")
    print(pool,json.dumps(evidence),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--panel",type=Path,default=ROOT/"artifacts/panel.npz")
    p.add_argument("--models",type=Path,default=ROOT/"outputs/models")
    p.add_argument("pools",nargs="+",choices=["csi300","csi800","all_a"])
    a=p.parse_args()
    for pool in a.pools:
        finalize(a.panel,pool,a.models)

