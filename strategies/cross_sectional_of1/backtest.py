"""Replay the original OF1 Top 50/Drop 5 rule through the CUFEL exchange."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.contrib.evaluate import backtest_daily


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "cross_sectional_factorvae"))
from execution import block_flags, course_execution

SEEDS = (42, 43, 44, 45, 46)
FIRST, LAST = "2024-01-02", "2026-11-12"
ACCOUNT = 1_000_000
FEES = {"open_cost": .00025, "close_cost": .00075, "min_cost": 0.}
LOT = 100


def replay(provider, panel, panel_audit, output):
    from qlib.data import D

    qlib.init(provider_uri=str(provider.resolve()), region=REG_CN, kernels=2,
              expression_cache=None, dataset_cache=None)
    dates = np.asarray(D.calendar(start_time=FIRST, end_time=LAST), dtype="datetime64[D]")
    all_dates = np.asarray(D.calendar(start_time="2023-12-29", end_time=LAST), dtype="datetime64[D]")
    signals = []
    for seed in SEEDS:
        frame = pd.read_parquet(output / f"signals_{seed}.parquet")
        frame["datetime"] = pd.to_datetime(frame.pop("date"))
        signal = frame.rename(columns={"ticker": "instrument"}).set_index(
            ["datetime", "instrument"], verify_integrity=True).sort_index().score
        np.testing.assert_array_equal(signal.index.unique("datetime").to_numpy(dtype="datetime64[D]"), all_dates[:-1])
        signals.append(signal)
    for signal in signals[1:]:
        pd.testing.assert_index_equal(signal.index, signals[0].index)
    candidates = sorted(signals[0].index.unique("instrument"))
    missing = json.loads(panel_audit.read_text())["last_missing_limits"]
    flags = block_flags(panel, dates, candidates, missing)
    Exchange, Dropout = course_execution(flags, dates, candidates, FEES, LOT)
    market = Exchange()
    for seed, signal in zip(SEEDS, signals):
        strategy = Dropout(signal=signal, topk=50, n_drop=5, hold_thresh=1,
                           risk_degree=.95, forbid_all_trade_at_limit=False)
        report, positions = backtest_daily(
            start_time=FIRST, end_time=LAST, strategy=strategy,
            account=ACCOUNT, benchmark="SH000300", exchange_kwargs={"exchange": market},
        )
        np.testing.assert_array_equal(report.index.to_numpy(dtype="datetime64[D]"), dates)
        report["net"] = report["return"] - report.cost
        report["nav"] = report.account / ACCOUNT
        report["holdings"] = [len(positions[day].get_stock_list()) for day in report.index]
        np.testing.assert_allclose(report.nav, (1 + report.net).cumprod(), atol=2e-11, rtol=0)
        if (report.cash < -1e-7).any() or report.holdings.iloc[0] <= 0:
            raise ValueError("Cash or opening trades do not reconcile")
        if not report.cost.between(report.turnover * FEES["open_cost"] - 1e-10,
                                   report.turnover * FEES["close_cost"] + 1e-10).all():
            raise ValueError("Invalid fee ledger")
        report.to_csv(output / f"nav_{seed}.csv", index_label="date")
        print(seed, len(report), float(report.nav.iloc[-1]), flush=True)
    (output / "execution.json").write_text(json.dumps(dict(
        first=FIRST, last=LAST, account=ACCOUNT, **FEES, trade_unit=LOT,
        risk_degree=.95, topk=50, n_drop=5, eligible_symbols=len(candidates),
        final_unknown_limits=int(flags.uncertain.sum()),
    ), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("panel_audit", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    options = parser.parse_args()
    replay(options.provider, options.panel, options.panel_audit, options.output)
