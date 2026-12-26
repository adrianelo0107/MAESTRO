# -*- coding: utf-8 -*-
"""
红利指增策略回测入口：运行回测 → 绩效指标 → 净值走势图（标注 9 项指标）
输出：output/净值走势.png、nav.csv、bench_nav.csv、metrics.csv、trades.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")

from backtest import DividendBacktest, compute_metrics  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# ---- 视觉规范（dataviz 参考调色板，浅色面）----
C_STRATEGY = "#257de0"   # categorical slot 1 blue
C_BENCH = "#f47230"      # categorical slot 2 orange
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
PAGE = "#f9f9f9"

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "sans-serif"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "grid.color": GRID,
    "grid.linewidth": 1.0,
    "axes.grid": True,
    "axes.grid.axis": "y",
})


def fmt_pct(x):
    return f"{x*100:+.2f}%"


def main():
    bt = DividendBacktest()
    nav, bench = bt.run()
    m = compute_metrics(nav, bench)
    print("==== 绩效指标 ====")
    for k, v in m.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    tr = bt.trades
    print(f"\n成交笔数: {len(tr)}, 买入 {len(tr[tr.side=='BUY'])}, 卖出 {len(tr[tr.side=='SELL'])}")
    if len(tr):
        print(tr.groupby([tr.date.dt.to_period("M"), "side"]).size().tail(8))

    # ---- 落盘 ----
    nav.to_csv(OUT / "nav.csv")
    bench.to_csv(OUT / "bench_nav.csv")
    pd.Series(m).to_csv(OUT / "metrics.csv")
    tr.to_csv(OUT / "trades.csv", index=False)

    # ---- 绘图（只画回测期，不含 2024-12-31 归一化基准日）----
    nav_p, bench_p = nav.iloc[1:], bench.iloc[1:]
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12.8, 8.4), sharex=True,
        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.08})

    # 上：净值曲线
    ax1.plot(nav_p.index, nav_p.values, color=C_STRATEGY, lw=2, solid_capstyle="round",
             label="策略净值（含分红再投资）")
    ax1.plot(bench_p.index, bench_p.values, color=C_BENCH, lw=2, solid_capstyle="round",
             label="上证红利指数 000015（价格指数）")
    # 端点标记：8px + 2px 表面环
    for series, c in ((nav_p, C_STRATEGY), (bench_p, C_BENCH)):
        ax1.scatter([series.index[-1]], [series.values[-1]], s=64, color=c,
                    zorder=5, linewidths=2, edgecolors="#ffffff")
        ax1.annotate(f"{series.values[-1]:.3f}", (series.index[-1], series.values[-1]),
                     xytext=(8, 0), textcoords="offset points", va="center",
                     fontsize=10, color=INK)
    ax1.legend(loc="upper left", frameon=False, fontsize=10, labelcolor=INK)
    ax1.set_title(f"红利指增策略回测  {nav_p.index[0]:%Y-%m-%d} ~ {nav_p.index[-1]:%Y-%m-%d}",
                  fontsize=15, color=INK, loc="left", pad=12)
    ax1.set_ylabel("净值", fontsize=11)
    ax1.tick_params(axis="both", labelsize=9)

    # 绩效指标框（用户要求标注的 9 项）
    lines = [
        ("策略收益", fmt_pct(m["策略收益"])),
        ("策略年化", fmt_pct(m["策略年化"])),
        ("超额收益", fmt_pct(m["超额收益"])),
        ("Alpha（年化）", fmt_pct(m["alpha"])),
        ("Beta", f"{m['beta']:.3f}"),
        ("夏普比率", f"{m['夏普']:.3f}"),
        ("胜率（跑赢基准）", f"{m['胜率']*100:.1f}%"),
        ("最大回撤", fmt_pct(m["最大回撤"])),
        ("信息比率", f"{m['信息比率']:.3f}"),
    ]
    box = "\n".join(f"{k:<8s} {v:>10s}" for k, v in lines)
    ax1.text(0.995, 0.985, "回测绩效指标\n" + box, transform=ax1.transAxes,
             ha="right", va="top", fontsize=9.5, color=INK,
             bbox=dict(boxstyle="round,pad=0.55", fc=PAGE, ec="none", alpha=0.96))

    # 下：回撤
    dd = nav_p / nav_p.cummax() - 1
    ax2.fill_between(dd.index, dd.values, 0, color=C_STRATEGY, alpha=0.10, lw=0)
    ax2.plot(dd.index, dd.values, color=C_STRATEGY, lw=1.5, solid_capstyle="round")
    ax2.set_ylabel("回撤", fontsize=11)
    ax2.yaxis.set_major_formatter(lambda x, _: f"{x*100:.0f}%")
    ax2.tick_params(axis="both", labelsize=9)
    # 最大回撤直接标注
    i_min = dd.idxmin()
    ax2.annotate(f"最大回撤 {dd.min()*100:.1f}%", (i_min, dd.min()),
                 xytext=(0, -14), textcoords="offset points", ha="center",
                 fontsize=9, color=INK2,
                 arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))

    ax1.spines[["top", "right"]].set_visible(False)
    ax2.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.005,
             "数据源：CUFEL Q-Star 研究数据通道（涨跌停/财报/指数）+ 本地分钟数据聚合日线 + baostock 复权因子；"
             "股息率为复权因子反推口径；组合收益含分红再投资，基准为价格指数",
             fontsize=8, color=INK2)
    fig.savefig(OUT / "净值走势.png", dpi=150, bbox_inches="tight")
    print(f"\n图表已保存: {OUT / '净值走势.png'}")


if __name__ == "__main__":
    main()
