"""Compare daily and staggered portfolios using the same five-session predictions."""
import json

import numpy as np
import pandas as pd

from portfolio import performance, simulate
from signal_metrics import cross_sectional_summary, realized_panel
from windows import CFG, ROOT, Windows


def compare():
    selected = json.loads((ROOT / "selected_strategy.json").read_text())
    pool = selected["trading_pool"]
    training = selected["training_pool"]
    horizon = selected["holding_sessions"]
    score_column = f"score_{horizon}"
    results = ROOT / "results"
    with np.load(ROOT / "artifacts/panel.npz") as archive:
        data = Windows(archive, pool)
    days = data.split("test")
    scores = pd.read_parquet(ROOT / f"outputs/models/{training}/scores.parquet",
                             columns=["date", "symbol", score_column],
                             filters=[("symbol", "in", data.stocks.tolist())])
    matrix = scores.pivot(index="date", columns="symbol", values=score_column).reindex(
        index=data.dates[days], columns=data.stocks).to_numpy()
    eligible = data.eligible[days]
    if not np.isfinite(matrix[eligible]).all():
        raise ValueError("Missing signal-day predictions for eligible stocks")
    matrix = np.where(eligible, matrix, np.nan)
    signal = cross_sectional_summary(matrix, realized_panel(data, days, eligible, horizon))

    def backtest(ranked, holding, fee):
        return simulate(data.dates, data.stocks, data.bars, ranked, holding,
                        days[0], days[-1], CFG["top_k"], fee)

    rows = []
    navs = {}
    targets = {}
    for rule, holding in (("staggered", horizon), ("daily", 1)):
        curve, targets[rule] = backtest(matrix, holding, CFG["one_way_fee"])
        gross, _ = backtest(matrix, holding, 0.)
        navs[rule] = curve.set_index("date", verify_integrity=True).nav
        rows.append(dict(rule=rule, training_pool=training, trading_pool=pool,
                         forecast_sessions=horizon, rebalance_cycle=holding,
                         target_dates=len(targets[rule]), **signal, **performance(curve),
                         zero_fee_CR=gross.nav.iloc[-1] / gross.nav.iloc[0] - 1))

    # Confirm both rules select identical names and execution dates on overlapping signals.
    columns = ["signal", "entry", "stocks"]
    common = targets["staggered"][columns]
    pd.testing.assert_frame_equal(common, targets["daily"][columns].iloc[:len(common)])
    published = pd.read_csv(results / "selected_nav.csv", index_col="date").block
    pd.testing.assert_series_equal(navs["staggered"], published, check_names=False)
    # Match the signal cut-off as a separate check of the four extra daily targets at test end.
    same_dates = matrix.copy()
    same_dates[len(common):] = np.nan
    matched_daily, _ = backtest(same_dates, 1, CFG["one_way_fee"])
    rows[0]["same_signal_dates_CR"] = rows[0]["CR"]
    rows[1]["same_signal_dates_CR"] = matched_daily.nav.iloc[-1] / matched_daily.nav.iloc[0] - 1

    close = pd.read_csv(results / "csi300_close.csv", index_col="date").close
    pd.testing.assert_index_equal(close.index, published.index)
    navs["csi300"] = close / close.iloc[0]
    pd.DataFrame(navs).to_csv(results / "rebalance_nav.csv")
    summary = pd.DataFrame(rows)
    summary.to_csv(results / "rebalance_comparison.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    compare()
