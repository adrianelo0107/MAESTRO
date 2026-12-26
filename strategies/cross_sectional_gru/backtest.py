"""Reproduce investment metrics and the equity figure for a completed set of score files."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from windows import CFG, ROOT, Windows
from portfolio import simulate, performance
from signal_metrics import information_ratio


def run(panel, models, out, pools):
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    fig, axes = plt.subplots(len(pools), 1, squeeze=False, figsize=(10, 3.2*len(pools)))
    for ax, pool in zip(axes[:,0], pools):
        with np.load(panel) as archive:
            data = Windows(archive, pool)
        days = data.split("test")
        pred = pd.read_parquet(models/pool/"scores.parquet")
        meta = json.loads((models/pool/"complete.json").read_text())
        final_score = json.loads((models/pool/"scoring.json").read_text())
        if not final_score["fp32"] or final_score["cudnn_allow_tf32"]:
            raise ValueError("Finalize full-precision scores before backtesting")
        if meta["smoke"] or not np.array_equal(sorted(pred.date.unique()),data.dates[days]):
            raise ValueError("Score dates do not match the full test")
        key = pred.set_index(["date","symbol"],verify_integrity=True)
        metrics = json.loads((models/pool/"prediction_metrics.json").read_text())
        daily = pd.read_csv(models/pool/"daily_metrics.csv")
        rank_icir = daily.groupby("horizon")["rank_ic"].agg(information_ratio)
        out_pool = out/pool
        out_pool.mkdir(exist_ok=True)
        for h in CFG["horizons"]:
            score = key[f"score_{h}"].unstack().reindex(index=data.dates[days], columns=data.stocks).to_numpy()
            if not np.array_equal(np.isfinite(score), data.eligible[days]):
                raise ValueError("Ranking candidates disagree with signal-day eligibility")
            curve, cohorts = simulate(data.dates,data.stocks,data.bars,score,h,days[0],days[-1],
                                      CFG["top_k"],CFG["one_way_fee"])
            curve.to_csv(out_pool/f"nav_{h}.csv",index=False)
            cohorts.to_csv(out_pool/f"cohorts_{h}.csv",index=False)
            perf = performance(curve,CFG["annual_days"])
            forecast = metrics[str(h)]
            rows.append(dict(pool=pool, horizon=h, ic=forecast["ic"], icir=forecast["icir"],
                             rank_ic=forecast["rank_ic"], rank_icir=rank_icir.loc[h], **perf,
                             **{k: forecast[k] for k in ("mse", "f1", "valid_ic_days")}))
            legend = f"{h} session" if h==1 else f"{h} sessions"
            ax.plot(pd.to_datetime(curve.date),curve.nav,label=legend,linewidth=1.3)
        ax.set_title({"csi300":"CSI 300","csi800":"CSI 800","all_a":"Shanghai and Shenzhen A shares"}[pool])
        ax.set_ylabel("Net asset value")
        ax.grid(alpha=.2)
        ax.legend(loc="best",ncol=4)
    result = pd.DataFrame(rows)
    result.to_csv(out/"comparison.csv",index=False)
    fig.tight_layout()
    fig.savefig(out/"equity.png",dpi=150)
    plt.close(fig)
    print(result[["pool","horizon","ic","rank_ic","AR","CR","SR","MDD"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--panel",type=Path,default=ROOT/"artifacts/panel.npz")
    p.add_argument("--models",type=Path,default=ROOT/"outputs/models")
    p.add_argument("--output",type=Path,default=ROOT/"outputs/backtest")
    p.add_argument("--pools",nargs="+",choices=["csi300","csi800","all_a"],default=["csi300","csi800","all_a"])
    a=p.parse_args()
    run(a.panel,a.models,a.output,a.pools)

