"""Measure the selected horizon on each model's original validation universe."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from signal_metrics import cross_sectional_summary, realized_panel
from train import FinancialGRU
from windows import CFG, ROOT, Windows


@torch.inference_mode()
def validation_summary(pool, horizon):
    with np.load(ROOT / "artifacts/panel.npz") as archive:
        data = Windows(archive, pool)
    days = data.split("validation")
    config = SimpleNamespace(input_dim=len(CFG["features"]), embedding_dim=CFG["hidden"],
                             gru_layers=CFG["layers"])
    model = FinancialGRU(config, len(CFG["horizons"])).eval()
    with np.load(ROOT / f"models/{pool}.npz") as archive:
        model.load_state_dict({k: torch.from_numpy(archive[k]) for k in model.state_dict()})
        scaler = archive["scaler"]
        column = archive["horizons"].tolist().index(horizon)
    eligible = data.eligible[days]
    scores = np.full(eligible.shape, np.nan, dtype=np.float32)
    for i, day in enumerate(days):
        stocks = np.flatnonzero(eligible[i])
        for start in range(0, len(stocks), 512):
            batch = stocks[start:start + 512]
            x = torch.from_numpy(data.inputs(day, batch, scaler))
            scores[i, batch] = model(x)[:, column].numpy()
    metrics = cross_sectional_summary(scores, realized_panel(data, days, eligible, horizon))
    return dict(pool=pool, horizon=horizon, start=data.dates[days[0]], end=data.dates[days[-1]],
                signal_days=len(days), **metrics)


if __name__ == "__main__":
    torch.set_num_threads(4)
    selected = json.loads((ROOT / "selected_strategy.json").read_text())
    results = []
    for pool in ("all_a", "csi300", "csi800"):
        row = validation_summary(pool, selected["holding_sessions"])
        results.append(row)
        print(row, flush=True)
    pd.DataFrame(results).to_csv(ROOT / "results/validation.csv", index=False)
