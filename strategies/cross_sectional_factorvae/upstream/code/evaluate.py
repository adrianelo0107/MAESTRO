"""Verify full-market scores independently, then backtest the main model inside CSI300."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from prepare import ROOT, PROVIDER, SPLITS, save_json


def evaluate(seed, settings, provider):
    import qlib
    from qlib.constant import REG_CN
    from qlib.contrib.evaluate import backtest_daily
    from qlib.contrib.strategy import TopkDropoutStrategy

    qlib.init(
        provider_uri=str(provider), region=REG_CN, kernels=2, expression_cache=None, dataset_cache=None
    )
    dest = ROOT / "runs" / str(seed)
    panel = ROOT / "panel"
    calendar = np.load(panel / "calendar.npy")
    labels = np.load(panel / "label.npy", mmap_mode="r")
    eligible = np.load(panel / "eligible.npy", mmap_mode="r")
    membership = np.load(panel / "csi300.npy", mmap_mode="r")
    test = pd.read_csv(dest / "test_daily.csv", parse_dates=["date"]).set_index("date")
    scores = json.loads((dest / "scores.json").read_text())
    with np.load(dest / "predictions.npz") as preds:
        days, tickers = preds["days"], preds["tickers"]
        mu, sd = preds["mean"], preds["risk"]
        np.testing.assert_array_equal(preds["calendar"], calendar[days])
        np.testing.assert_array_equal(tickers, np.load(panel / "tickers.npy"))
    start, end = map(np.datetime64, SPLITS["test"])
    trading_days = np.flatnonzero((calendar >= start) & (calendar <= end))
    np.testing.assert_array_equal(days, np.r_[trading_days[0] - 1, trading_days])
    np.testing.assert_array_equal(test.index.values.astype("datetime64[D]"), calendar[trading_days[:-2]])
    np.testing.assert_array_equal(np.isfinite(mu), eligible[:, days].T)
    np.testing.assert_array_equal(np.isfinite(sd), eligible[:, days].T)
    assert np.all(sd[np.isfinite(sd)] > 0)
    for row, day in enumerate(trading_days[:-2], start=1):
        keep = eligible[:, day] & np.isfinite(labels[:, day])
        rec = test.loc[pd.Timestamp(calendar[day])]
        assert keep.sum() == rec.stocks
        check = spearmanr(mu[row, keep], labels[keep, day]).statistic
        np.testing.assert_allclose(rec.RankIC, check, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(test.RankIC.mean(), scores["rank_ic"])
    np.testing.assert_allclose(test.RankIC.mean() / test.RankIC.std(), scores["rank_icir"])
    score_rows, stocks = np.where(membership[:, days].T & np.isfinite(mu))
    idx = pd.MultiIndex.from_arrays(
        [pd.to_datetime(calendar[days[score_rows]]), tickers[stocks]], names=["datetime", "instrument"]
    )
    signal = pd.Series(mu[score_rows, stocks], index=idx, name="score").sort_index()
    strategy = TopkDropoutStrategy(
        signal=signal, topk=settings["topk"], n_drop=settings["n_drop"], hold_thresh=1, risk_degree=0.95
    )
    report, positions = backtest_daily(
        start_time=str(calendar[trading_days[0]]),
        end_time=str(calendar[trading_days[-1]]),
        strategy=strategy,
        account=settings["account"],
        benchmark="SH000300",
        exchange_kwargs=dict(
            freq="day",
            codes=np.unique(tickers[stocks]).tolist(),
            deal_price="close",
            **{key: settings[key] for key in ["open_cost", "close_cost", "min_cost", "limit_threshold"]},
        ),
    )
    report["net"] = report["return"] - report["cost"]
    report["excess"] = report["net"] - report["bench"]
    report["holdings"] = [len(positions[d].get_stock_list()) for d in report.index]
    np.testing.assert_array_equal(report.index.values.astype("datetime64[D]"), calendar[trading_days])
    assert np.isfinite(report[["net", "excess", "cost", "bench"]]).all().all()
    assert (report["cost"] >= 0).all() and report["cost"].sum() > 0 and report.holdings.iloc[0] > 0
    report.to_csv(dest / "portfolio_daily.csv", index_label="date")
    annual = settings["annual_days"]
    excess = report["excess"]
    cum = np.r_[0.0, excess.cumsum()]
    metrics = dict(
        seed=seed,
        days=len(excess),
        ar=float(annual * excess.mean()),
        sr=float(np.sqrt(annual) * excess.mean() / excess.std(ddof=1)),
        mdd=float((np.maximum.accumulate(cum) - cum).max()),
        net_annual=float(annual * report.net.mean()),
        benchmark_annual=float(annual * report.bench.mean()),
        cost_annual=float(annual * report.cost.mean()),
        mean_holdings=float(report.holdings.mean()),
        score_rows_verified=int(test.stocks.sum()),
        signals=int(np.isfinite(mu).sum()),
        start=str(calendar[trading_days[0]]),
        end=str(calendar[trading_days[-1]]),
    )
    save_json(dest / "portfolio.json", metrics)
    print(metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--provider", type=Path, default=PROVIDER)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    evaluate(args.seed, config["backtest"], args.provider)
