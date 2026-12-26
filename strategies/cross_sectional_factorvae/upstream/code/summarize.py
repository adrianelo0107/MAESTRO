"""Aggregate single-seed experiments with equal weight across dates and across seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def summarize(results, targets):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    with np.load(targets) as inputs:
        dates, tickers = inputs["calendar"], inputs["tickers"]
        labels, eligible = inputs["label"], inputs["eligible"]
        index_member, scored = inputs["csi300"], inputs["scored"]
    observed = eligible & np.isfinite(labels)
    rows, by_year = [], []
    for seed in config["seeds"]:
        folder = results / str(seed)
        score = json.loads((folder / "scores.json").read_text())
        portfolio = json.loads((folder / "portfolio.json").read_text())
        history = pd.read_csv(folder / "history.csv")
        best = history.loc[history.valid_rank_ic.idxmax()]
        assert best.epoch == score["best_epoch"]
        daily = pd.read_csv(folder / "test_daily.csv", parse_dates=["date"])
        with np.load(folder / "predictions.npz") as predictions:
            np.testing.assert_array_equal(predictions["calendar"], dates)
            np.testing.assert_array_equal(predictions["tickers"], tickers)
            mu = predictions["mean"]
        np.testing.assert_array_equal(np.isfinite(mu), eligible)
        np.testing.assert_array_equal(daily.date.values.astype("datetime64[D]"), dates[scored])
        np.testing.assert_array_equal(daily.stocks, observed[scored].sum(axis=1))
        all_ic, index_ic = [], []
        for i in np.flatnonzero(scored):
            keep = observed[i]
            all_ic.append(spearmanr(mu[i, keep], labels[i, keep]).statistic)
            members = keep & index_member[i]
            index_ic.append(spearmanr(mu[i, members], labels[i, members]).statistic)
        np.testing.assert_allclose(all_ic, daily.RankIC, atol=1e-12)
        daily["csi300_rank_ic"] = index_ic
        trading = pd.read_csv(folder / "portfolio_daily.csv", parse_dates=["date"])
        excess = trading["return"] - trading["cost"] - trading["bench"]
        np.testing.assert_allclose(excess, trading.excess, atol=1e-14)
        curve = np.r_[0.0, excess.cumsum()]
        annual = config["backtest"]["annual_days"]
        ar, sr = annual * excess.mean(), np.sqrt(annual) * excess.mean() / excess.std()
        mdd = (np.maximum.accumulate(curve) - curve).max()
        np.testing.assert_allclose([ar, sr, mdd], [portfolio[k] for k in ["ar", "sr", "mdd"]])
        np.testing.assert_allclose(
            [daily.RankIC.mean(), daily.RankIC.mean() / daily.RankIC.std()],
            [score["rank_ic"], score["rank_icir"]],
        )
        rows.append(
            {
                "csi300_rank_ic": daily.csi300_rank_ic.mean(),
                **{
                    k: score[k]
                    for k in ["seed", "epochs", "best_epoch", "valid_rank_ic", "rank_ic", "rank_icir"]
                },
                **{
                    k: portfolio[k]
                    for k in [
                        "ar",
                        "sr",
                        "mdd",
                        "cost_annual",
                        "net_annual",
                        "benchmark_annual",
                        "mean_holdings",
                    ]
                },
            }
        )
        for year, group in daily.groupby(daily.date.dt.year):
            ret = excess[trading.date.dt.year.eq(year)]
            by_year.append(
                dict(
                    seed=seed,
                    year=year,
                    rank_days=len(group),
                    trade_days=len(ret),
                    rank_ic=group.RankIC.mean(),
                    csi300_rank_ic=group.csi300_rank_ic.mean(),
                    rank_icir=group.RankIC.mean() / group.RankIC.std(),
                    excess_ar=annual * ret.mean(),
                    positive_ic_fraction=(group.RankIC > 0).mean(),
                )
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(results / "by_seed.csv", index=False)
    frame.drop(columns=["seed", "epochs", "best_epoch"]).agg(["mean", "std"]).to_csv(
        results / "summary.csv"
    )
    yearly = pd.DataFrame(by_year)
    yearly.to_csv(results / "annual_by_seed.csv", index=False)
    print(frame.to_string(index=False))
    print(yearly.drop(columns="seed").groupby("year").mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
    parser.add_argument("--targets", type=Path, default=Path(__file__).resolve().parents[1] / "exports/test_targets.npz")
    args = parser.parse_args()
    summarize(args.runs, args.targets)
