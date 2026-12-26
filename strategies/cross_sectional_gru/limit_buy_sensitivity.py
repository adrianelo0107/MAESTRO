"""Paired next-close backtests using one set of saved GRU predictions."""
import json

import numpy as np
import pandas as pd

from portfolio import performance, simulate
from signal_metrics import cross_sectional_summary, realized_panel
from windows import CFG, ROOT, Windows


def compare():
    selected = json.loads((ROOT / "selected_strategy.json").read_text(encoding="utf-8"))
    training_pool = selected["training_pool"]
    horizon = selected["holding_sessions"]
    score_column = f"score_{horizon}"
    scores_path = ROOT / "outputs/models" / training_pool / "scores.parquet"
    frame = pd.read_parquet(scores_path, columns=["date", "symbol", score_column])
    scores = frame.set_index(["date", "symbol"], verify_integrity=True)[score_column].unstack()
    output = ROOT / "outputs/limit_buy_sensitivity"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    selected_nav = {}
    for pool in dict.fromkeys([selected["trading_pool"], training_pool]):
        with np.load(ROOT / "artifacts/panel.npz") as archive:
            data = Windows(archive, pool)
        days = data.split("test")
        ranked = scores.reindex(index=data.dates[days], columns=data.stocks).to_numpy()
        eligible = data.eligible[days]
        if not np.isfinite(ranked[eligible]).all():
            raise ValueError("Selected weights have missing test scores")
        ranked = np.where(eligible, ranked, np.nan)
        signal = cross_sectional_summary(ranked, realized_panel(data, days, eligible, horizon))
        baseline_cohorts = None
        for allow in (False, True):
            curve, cohorts = simulate(data.dates, data.stocks, data.bars, ranked, horizon,
                                      days[0], days[-1], CFG["top_k"], CFG["one_way_fee"],
                                      fill_at_upper_limit=allow)
            metrics = performance(curve, CFG["annual_days"])
            selection = cohorts[["signal", "entry", "scheduled_exit", "stocks"]]
            if allow:
                pd.testing.assert_frame_equal(selection, baseline_cohorts)
            else:
                baseline_cohorts = selection
                if pool == training_pool:
                    ref = pd.read_csv(ROOT / "results/comparison.csv").query("pool == @pool and horizon == @horizon")
                elif pool == "csi300":
                    ref = pd.read_csv(ROOT / "results/common_csi300.csv").query(
                        "trained_on == @training_pool and horizon == @horizon")
                else:
                    ref = None
                if ref is not None:
                    columns = ["AR", "CR", "SR", "MDD", "blocked_buys", "total_fees"]
                    np.testing.assert_allclose([metrics[k] for k in columns],
                                               ref[columns].iloc[0].to_numpy(), atol=1e-12, rtol=1e-12)
            name = "fill" if allow else "block"
            curve.to_csv(output / f"{pool}_{name}_nav.csv", index=False)
            if pool == selected["trading_pool"]:
                selected_nav[name] = curve.set_index("date", verify_integrity=True)["nav"]
            rows.append(dict(trained_on=training_pool, trading_pool=pool, horizon=horizon,
                             start=curve.date.iloc[0], end=curve.date.iloc[-1], cohorts=len(cohorts),
                             upper_limit_buy=name, **signal, **metrics))
    summary = pd.DataFrame(rows)
    summary.to_csv(ROOT / "results/limit_buy_sensitivity.csv", index=False)
    pd.testing.assert_index_equal(selected_nav["block"].index, selected_nav["fill"].index)
    pd.DataFrame(selected_nav).to_csv(ROOT / "results/selected_nav.csv")
    print(summary[["trading_pool", "upper_limit_buy", "AR", "CR", "SR", "MDD", "blocked_buys"]].to_string(index=False))


if __name__ == "__main__":
    compare()
