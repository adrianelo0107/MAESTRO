"""Plot the annual five-day GRU whole-lot account and the CSI 300 price index."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def main():
    root = Path(__file__).resolve().parents[1]
    results = root / "results"
    ledger = root.parent / "cross_sectional_factorvae/results/gru_lots_nav.csv"
    gru = pd.read_csv(ledger, index_col="date", parse_dates=["date"])["nav"]
    market = pd.read_csv(results / "annual_nav.csv", index_col="date", parse_dates=["date"])["csi300"]
    pd.testing.assert_index_equal(gru.index, market.index)
    if gru.empty or not gru.index.is_unique or not gru.index.is_monotonic_increasing:
        raise ValueError("Expected an ordered daily account")
    nav = pd.concat([gru, market], axis=1)
    if not np.isfinite(nav).all().all() or (nav <= 0).any().any():
        raise ValueError("Invalid daily NAV")
    returns = nav.div(nav.iloc[0]).sub(1)

    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"],
                         "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(10.4, 4.35))
    fig.subplots_adjust(left=.09, right=.89, bottom=.16, top=.84)
    ax.set_title("年度 GRU 五日分批策略与沪深 300", loc="left", fontsize=15, pad=14)
    for key, label, color, style in [
        ("nav", "GRU 五日分批 Top 30（扣费后）", "#155ca2", "-"),
        ("csi300", "沪深 300 价格指数", "#397a52", "--"),
    ]:
        series = returns[key]
        ax.plot(series.index, series, label=label, color=color, linestyle=style, linewidth=1.6)
        ax.annotate(f"{series.iloc[-1]:+.2%}", (series.index[-1], series.iloc[-1]),
                    xytext=(7, 0), textcoords="offset points", va="center", color=color)
    ax.set(xlim=(gru.index[0], gru.index[-1]), ylabel="累计收益率")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.set_xticks([gru.index[0], *pd.date_range(f"{gru.index[0].year}-07-01",
                                                gru.index[-1], freq="2QS-JAN"), gru.index[-1]])
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", frameon=False)
    stem = results / "annual_gru_lots_vs_csi300_return"
    fig.savefig(stem.with_suffix(".png"), dpi=240)
    fig.savefig(stem.with_suffix(".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
