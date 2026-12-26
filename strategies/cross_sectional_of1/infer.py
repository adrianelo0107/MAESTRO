"""Run the sealed shared OF1 head and save point-in-time CSI 300 signals."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import torch


ROOT = Path(__file__).resolve().parent
SESSION = ROOT / "upstream/session"
ORIGINAL = Path.home() / "FactorVAE_session_factor_20261126"
sys.path[:0] = [str(SESSION / "opponent_factor"), str(SESSION)]
from fit_op import forecast, net
from op_data import OpponentData, teacher_path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def score(seed):
    original = ORIGINAL / "opponent_factor"
    folder = original / f"fits/late/shared/{seed}"
    lock = json.loads((folder / "lock.json").read_text())
    sealed = json.loads((original / "frozen.json").read_text())
    assert digest(folder / "lock.json") == sealed["locks"][f"late/{seed}/shared"]
    weights = folder / "best.pt"
    assert digest(weights) == lock["weights"]
    assert digest(teacher_path("confirm", seed)) == lock["source"]["teacher"]
    assert digest(original / f"init/late/{seed}/ridge.pt") == lock["source"]["ridge"]
    assert lock["last_valid_exit"] <= "2023-12-29"
    data = OpponentData("confirm", seed, labels=False)
    model = net("confirm", seed, data.device)
    model.load_state_dict(torch.load(weights, weights_only=True, map_location=data.device))
    chosen = np.flatnonzero((data.dates >= np.datetime64("2023-12-29")) &
                            (data.dates < np.datetime64("2026-11-12")))
    if seed == 42:
        probe = chosen[-3:]
        standalone = next(forecast(model, data, probe[:1], "shared"))[1]
        padded = next(forecast(model, data, probe, "shared"))[1]
        np.testing.assert_allclose(standalone, padded, rtol=1e-4, atol=5e-5)
        print("Single-day and padded-batch inference match", flush=True)
    panel = SESSION / "panels/confirm"
    with np.load(panel / "index.npz") as archive:
        tickers = archive["tickers"]
    outcomes = np.load(panel / "legs.npy", mmap_mode="r")[:, 0]
    old = original / f"pred/late_{seed}"
    with np.load(old / "index.npz") as archive:
        old_stock, old_dates, old_off = (archive[key] for key in ("stock", "dates", "offsets"))
    old_dates = old_dates.astype("datetime64[D]")
    with np.load(old / "scores.npz") as archive:
        old_score = archive["of_shared_csi"]
    old_names = np.load(Path.home() / "FactorVAE_rank_period_2025/base/panel/tickers.npy")
    scale = lock["best"]["scale"]
    signals, metrics, reconciliation = [], [], []
    for day, output in forecast(model, data, chosen, "shared"):
        sl = slice(data.off[day], data.off[day + 1])
        date, stock, members = str(data.dates[day]), tickers[data.stock[sl]], data.mem[sl]
        blended = output[:, :2] + scale * (output[:, 2:4] - output[:, :2])
        if not np.isfinite(blended).all() or members.sum() < 200:
            raise ValueError(f"Incomplete {date} predictions")
        signals.append(pd.DataFrame({"date": date, "ticker": stock[members], "score": blended[members, 1]}))
        target = outcomes[sl]
        for universe, pool, column in (("all_a", np.ones(len(target), bool), 0), ("csi300", members, 1)):
            known = pool & np.isfinite(target)
            if known.sum() > 1:
                x, y = blended[known, column], target[known]
                metrics.append((date, universe, known.sum(), np.corrcoef(x, y)[0, 1],
                                np.corrcoef(rankdata(x), rankdata(y))[0, 1]))
        if date.startswith("2024"):
            i = np.searchsorted(old_dates, data.dates[day])
            if i < len(old_dates) and old_dates[i] == data.dates[day]:
                os = slice(old_off[i], old_off[i + 1])
                _, a, b = np.intersect1d(stock, old_names[old_stock[os]], return_indices=True)
                x, y = blended[a, 1], old_score[os][b]
                reconciliation.append((date, len(a), float(np.max(abs(x-y))),
                                       float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    pd.concat(signals, ignore_index=True).to_parquet(out / f"signals_{seed}.parquet", index=False)
    pd.DataFrame(metrics, columns=["date", "pool", "n", "IC", "RankIC"]).to_csv(
        out / f"prediction_{seed}.csv", index=False)
    audit = pd.DataFrame(reconciliation, columns=["date", "matches", "max_abs_error", "score_rank_corr"])
    audit.to_csv(out / f"reference_{seed}.csv", index=False)
    if audit.empty or audit.score_rank_corr.median() < .995:
        raise ValueError(audit.describe().to_string())
    (out / f"weights_{seed}.json").write_text(json.dumps(dict(
        seed=seed, weight_sha256=lock["weights"], teacher_sha256=lock["source"]["teacher"],
        ridge_sha256=lock["source"]["ridge"], epoch=lock["best"]["epoch"], scale=scale,
    ), indent=2))
    print(seed, len(chosen), audit.score_rank_corr.min(), audit.score_rank_corr.median(), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    score(int(sys.argv[1]))
