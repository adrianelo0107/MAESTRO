"""Compare the OF1 five-seed mean with the existing annual GRU and price index."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
GRU = ROOT.parent / "cross_sectional_gru"
FACTORVAE = ROOT.parent / "cross_sectional_factorvae"
sys.path.insert(0, str(FACTORVAE))
from compare import financial, prediction_metrics

OUT = ROOT / "results"
SEEDS = (42, 43, 44, 45, 46)
LABELS = {"csi300": "沪深 300 价格指数", "gru": "年度重训 GRU", "of1": "OF1 五种子均值"}


def plot(nav):
    figure, ax = plt.subplots(figsize=(10.5, 4.1), layout="constrained")
    for key, label, style, color in (
        ("csi300", "CSI 300 price index", "--", "#376749"),
        ("gru", "Annual GRU", "-", "#b65a1e"),
        ("of1", "OF1 (5-seed mean)", "-", "#1a5d99"),
    ):
        ax.plot(nav.index, nav[key], label=label, color=color, linestyle=style, linewidth=1.6)
    ax.set(xlim=(nav.index[0], nav.index[-1]), ylabel="Net asset value",
           title="CUFEL fees and 100-share lots | 2024–2026")
    ax.grid(axis="y", color="#d5dadd", alpha=.8)
    ax.legend(loc="upper left", ncol=3, fontsize=8.5)
    figure.savefig(OUT / "of1_gru_market.png", dpi=250)
    plt.close(figure)


def daily_series(path, name):
    return pd.read_csv(path, index_col="date", parse_dates=True)[name]


def json_file(name):
    return json.loads((OUT / name).read_text())


def main():
    seeds = pd.concat({seed: daily_series(OUT / f"nav_{seed}.csv", "nav") for seed in SEEDS}, axis=1)
    if seeds.isna().any().any():
        raise ValueError("Inconsistent OF1 execution calendar")
    nav = pd.DataFrame({
        "csi300": daily_series(GRU / "results/annual_nav.csv", "csi300"),
        "gru": daily_series(FACTORVAE / "results/gru_lots_nav.csv", "nav"),
        "of1": seeds.mean(axis=1),
    })
    if nav.isna().any().any() or len(nav) != 692 or str(nav.index[-1].date()) != "2026-11-12":
        raise ValueError("Inconsistent comparison calendars")
    bench = (1 + daily_series(OUT / f"nav_{SEEDS[0]}.csv", "bench")).cumprod()
    np.testing.assert_allclose(nav.csi300, bench / bench.iloc[0], atol=1e-6, rtol=0)
    financials = pd.DataFrame([row for column in nav for row in financial(nav[column].to_numpy(), nav.index, column)])
    seed_financials = pd.DataFrame([row for seed in seeds for row in financial(seeds[seed].to_numpy(), seeds.index, "of1", seed)])
    nav.to_csv(OUT / "nav.csv", index_label="date")
    financials.to_csv(OUT / "financial.csv", index=False, encoding="utf-8-sig")
    seed_financials.to_csv(OUT / "financial_by_seed.csv", index=False, encoding="utf-8-sig")
    daily = pd.concat([pd.read_csv(OUT / f"prediction_{seed}.csv").assign(seed=seed) for seed in SEEDS])
    prediction_rows = []
    for pool, data in daily.groupby("pool", sort=False):
        averages = data.groupby("date")[["IC", "RankIC"]].mean()
        # The first signal is only used to initialize the first 2024 position.
        averages = averages.loc["2024-01-01":]
        prediction_rows.extend(prediction_metrics(averages, pd.to_datetime(averages.index), "OF1", pool, 1))
    predictions = pd.DataFrame(prediction_rows)
    predictions.to_csv(OUT / "prediction.csv", index=False, encoding="utf-8-sig")
    plot(nav)
    audit = json_file("course_overlay.json")
    features = json_file("features.json")
    execution = json_file("execution.json")
    refs = pd.concat([pd.read_csv(OUT / f"reference_{seed}.csv") for seed in SEEDS])
    score_table = [
        "| 区间 | 股票池 | 信号日 | IC | ICIR | RankIC | RankICIR |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in predictions.itertuples():
        pool = "沪深 300" if row.pool == "csi300" else "沪深全 A"
        score_table.append(f"| {row.period} | {pool} | {row.sessions} | {row.IC:.4f} | "
                           f"{row.ICIR:.4f} | {row.RankIC:.4f} | {row.RankICIR:.4f} |")
    financial_table = [
        "| 区间 | 组合 | 累计收益 | 年化收益 | 夏普 | 最大回撤 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for period, group in financials.groupby("period", sort=False):
        for row in group.itertuples():
            financial_table.append(f"| {period} | {LABELS[row.model]} | {row.CR:.2%} | "
                                   f"{row.AR:.2%} | {row.SR:.3f} | {row.MDD:.2%} |")
    seeds_table = [
        "| 种子 | 最佳轮次 | 混合系数 | 全期累计收益 | 2026 年累计收益 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        selected = json_file(f"weights_{seed}.json")
        performance = seed_financials[seed_financials.seed == seed].set_index("period")
        seeds_table.append(f"| {seed} | {selected['epoch']} | {selected['scale']:.2f} | "
                           f"{performance.loc['全期', 'CR']:.2%} | {performance.loc['2026', 'CR']:.2%} |")
    year_rows = "，".join(f"{year} 年 {n:,} 条" for year, n in sorted(audit["course_rows_used_by_year"].items()))
    first_two_years = nav.loc[:"2025"].iloc[-1] - 1
    note = f"""
# OF1 与年度重训 GRU 整手回测

2024-01-02 至 2026-11-12，共 {len(nav)} 个交易日。沪深 300 价格指数以 2024 年首个交易日收盘归一化。策略净值以各自的期初资金归一化。OF1 用 2023-12-29 收盘信号在首个交易日建仓，GRU 的既有账本于第二个交易日开始成交。

![市场、GRU 和 OF1 净值](results/of1_gru_market.png)

## 投资结果

2024–2025 年累计收益，OF1 为 **{first_two_years.of1:.2%}**，年度重训 GRU 为 {first_two_years.gru:.2%}，沪深 300 为 {first_two_years.csi300:.2%}。

{chr(10).join(financial_table)}

两种策略的初始资金均为 100 万元，买入费 0.025%，卖出费 0.075%，无最低费，买卖按 100 股整手。OF1 用信号日沪深 300 成分和专用分数，沿用 Top50/Drop5、95% 投资参数及下一交易日收盘执行。方向性涨跌停、停牌和 T+1 沿用 CUFEL 回测设置；缺少官方末日限价的候选股有 {execution['final_unknown_limits']} 只，沿用原行情面板的保守边界。GRU 使用此前保存的年度重训、5 日分批持有回测。期末按收盘价计值。

OF1 每个种子独立仿真，逐日取五条扣费净值的算术平均。AR 和 SR 按每年 252 个交易日计算，SR 的无风险利率取零。

{chr(10).join(seeds_table)}

## 特征与数据覆盖

- 2024 和预热期使用原 OF1 的 Qlib 历史量价。课程接口对抽查的 2024 日期没有返回量价和复权记录。
- 2025-01-02 至 2026-11-12 用课程原始分钟线聚合 OHLC、成交量和成交额。以元和股计算 VWAP，再按 Qlib 原训练口径统一为复权价、复权成交手数以及千元成交额。课程量价实际写入 {audit['overlaid_rows']:,} 条，其中{year_rows}。可对照的 {audit['close_comparable_rows']:,} 条记录中，{audit['close_matching_within_1_1_cents']:,} 条收盘价与 Qlib 未复权收盘相差不超过 0.011 元。Qlib 仍提供指数、历史成分和复权衔接，并保留 {audit['qlib_fallback_traded_rows']:,} 条没有对应课程日线的有成交记录。见[来源审计](results/course_overlay.json)。
- FactorVAE 教师沿用原 Qlib Alpha158 表达式中的 20 列、冻结的训练期中心和尺度、连续 20 个有效交易日输入。完整 OF1 另计算行情与相对排名、跨期限路径、价格格点、星期条件、市场状态、异组组合暴露和 23 档残差分布，再读出沪深 300 专用分数。历史递推从 2006 年开始。[20 列表达式](results/alpha158.json) · [量价字段](results/design.json) · [市场状态](results/regime.json) · [入场路径](results/entry.json) · [风险暴露](results/risk.json)
- 复用训练于 2015–2022、验证于 2023 的五个锁定权重。2024 纯 Qlib 部分与归档分数的截面 Spearman 中位数为 {refs.score_rank_corr.median():.6f}，最低为 {refs.score_rank_corr.min():.6f}。原项目已用 2024–2025 评估过 OF1，这两年用于迁移复核。原报告的 54.83% 使用另一套交易费、最小费用和成交约束。

## 预测指标

OF1 的标签为信号日之后第一日收盘至第二日收盘的收益。每日先对五个种子的 IC、RankIC 取均值，再按期间汇总。ICIR 和 RankICIR 用日均值除以日度总体标准差，不年化。

{chr(10).join(score_table)}

逐日[净值](results/nav.csv)和[完整指标](results/financial.csv)可复算图表。
""".strip()
    (ROOT / "OF1回测报告.md").write_text(note + "\n", encoding="utf-8")
    print(financials.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
