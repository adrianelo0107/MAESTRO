"""Plot the selected strategy or its rebalancing comparison against the CSI 300."""
import argparse
from pathlib import Path
from shutil import copyfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main(compare_rebalancing=False):
    results = Path(__file__).resolve().parents[1] / "results"
    strategy = pd.read_csv(results / "selected_nav.csv", usecols=["date", "block"],
                           index_col="date", parse_dates=["date"])["block"]
    close = pd.read_csv(results / "csi300_close.csv", index_col="date", parse_dates=["date"])["close"]
    if (strategy.empty or not strategy.index.is_unique or not strategy.index.is_monotonic_increasing
            or not close.index.equals(strategy.index)):
        raise ValueError("Strategy and CSI 300 must cover the same ordered trading dates")
    for values in (strategy, close):
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Invalid observations in {values.name}")

    benchmark = close / close.iloc[0]
    series = {"GRU Top 30 (net of fees)": strategy / strategy.iloc[0]}
    title = "CSI 300 | GRU Top 30, 5-session holding period"
    filename = "selected_nav"
    if compare_rebalancing:
        comparison = pd.read_csv(results / "rebalance_nav.csv", index_col="date", parse_dates=["date"])
        pd.testing.assert_index_equal(strategy.index, comparison.index)
        np.testing.assert_allclose(comparison.staggered, strategy)
        np.testing.assert_allclose(comparison.csi300, benchmark)
        if not np.isfinite(comparison.daily).all() or (comparison.daily <= 0).any():
            raise ValueError("Invalid daily-rebalance NAV")
        series = {"5-session cohorts": strategy, "Daily rebalancing": comparison.daily}
        title = "CSI 300 | GRU Top 30, same 5-session forecast"
        filename = "rebalance_nav"
    series["CSI 300 price index"] = benchmark
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for label, values in series.items():
        ax.plot(values.index, values, label=label, linewidth=1.3)
    ax.set_title(title)
    ax.set_ylabel("Net asset value")
    ax.grid(alpha=0.2)
    ax.legend(loc="best", ncol=len(series))
    fig.tight_layout()
    fig.savefig(results / f"{filename}.png", dpi=300)
    fig.savefig(results / f"{filename}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    if not compare_rebalancing:
        dated_name = f"strategy_vs_csi300_{strategy.index[0].year}_{strategy.index[-1].year}"
        for extension in ("png", "pdf"):
            copyfile(results / f"{filename}.{extension}", results / f"{dated_name}.{extension}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare-rebalancing", action="store_true")
    main(parser.parse_args().compare_rebalancing)
