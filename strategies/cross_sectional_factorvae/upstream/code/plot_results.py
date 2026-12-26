"""Plot the realized test-period paths from the downloaded daily records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter


def plot(results):
    seeds = json.loads(Path(__file__).with_name("config.json").read_text())["seeds"]
    ranking, excess = {}, {}
    for seed in seeds:
        folder = results / str(seed)
        daily = pd.read_csv(folder / "test_daily.csv", parse_dates=["date"], index_col="date")
        portfolio = pd.read_csv(folder / "portfolio_daily.csv", parse_dates=["date"], index_col="date")
        ranking[seed] = daily.RankIC.rolling(20, min_periods=20).mean()
        excess[seed] = portfolio.excess.cumsum()
    ic, pnl = pd.DataFrame(ranking).dropna(), pd.DataFrame(excess)
    plt.rcParams.update({"font.family":"sans-serif", "font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"],
                         "axes.spines.top":False, "axes.spines.right":False, "axes.unicode_minus":False,
                         "font.size":10, "pdf.fonttype":42})
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.4, 5.5), sharex=True, layout="constrained")
    top.fill_between(ic.index, ic.min(axis=1).to_numpy(), ic.max(axis=1).to_numpy(),
                     color="#9cc6ca", alpha=.55, label="五个种子的范围")
    top.plot(ic.index, ic.mean(axis=1), color="#195464", lw=1.8, label="种子均值")
    top.set_title("全 A 股横截面排序", loc="left", fontweight="bold")
    top.set_ylabel("20 日平均 Rank IC")
    top.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)
    palette = ["#286078", "#b54e38", "#43826b", "#885c91", "#aa7628"]
    for seed, color in zip(seeds, palette):
        bottom.plot(pnl.index, pnl[seed], color=color, lw=1.3, label=str(seed))
    bottom.set_title("沪深 300 成分股 Top50–Drop5 组合", loc="left", fontweight="bold")
    bottom.set_ylabel("累计净超额收益")
    bottom.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    bottom.legend(loc="upper left", ncol=5, frameon=False, fontsize=8.5, columnspacing=1.1)
    bottom.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,4,7,10]))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    for ax in (top, bottom):
        ax.axhline(0, color="#71767a", lw=.7)
        ax.grid(axis="y", color="#9ba6a8", alpha=.20)
        ax.tick_params(length=3)
    for suffix in ["png", "pdf"]:
        fig.savefig(results / f"test_paths.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    plot(parser.parse_args().runs)

