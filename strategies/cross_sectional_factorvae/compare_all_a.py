"""Compare full-market and CSI 300 selection using the same five fixed FactorVAE models."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare import financial, prediction_metrics
from experiment import CFG, ROOT, digest, save_json

OUT = ROOT/"results/all_a"
CACHE = ROOT/"artifacts/all_a"
INDEX_URL = "https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=000985&startDate=20241113&endDate=20261112"
MODES = {"fractional":"连续份额","lots":"100 股整手"}
POOLS = {"all_a":"沪深全 A 选股","csi300":"沪深 300 选股","csi_all_share":"中证全指","csi300_index":"沪深 300 指数"}
VARIANTS = {"all_a":{"fractional":"fractional","lots":"lots"},
            "csi300":{"fractional":"csi_fractional","lots":"csi_lots"}}


def plot(nav):
    fig, axes = plt.subplots(2,1,figsize=(10,5.7),layout="constrained",sharex=True,sharey=True)
    fig.suptitle("Fixed FactorVAE | Selection universe comparison")
    for ax,(mode,title) in zip(axes,[("fractional","Fractional shares"),("lots","100-share lots")]):
        keys = [f"all_a_{mode}_{seed}" for seed in CFG["seeds"]]
        ax.fill_between(nav.index,nav[keys].min(axis=1),nav[keys].max(axis=1),color="#2c689f",alpha=.14,
                        linewidth=0,label="All A: seed range")
        for name,label,color,linestyle in (
            (f"all_a_{mode}","All Shanghai/Shenzhen A shares","#145f98","-"),
            (f"csi300_{mode}","CSI 300 constituents","#b55c20","-"),
            ("csi_all_share","CSI All Share price index","#397458","--"),
            ("csi300_index","CSI 300 price index","#777b82",":"),
        ):
            ax.plot(nav.index,nav[name],label=label,color=color,linestyle=linestyle,linewidth=1.5)
        ax.set(xlim=(nav.index[0],nav.index[-1]),ylabel="Net asset value",title=title)
        ax.grid(axis="y",alpha=.24)
    axes[0].legend(ncol=2,fontsize=8)
    fig.savefig(OUT/"nav.png",dpi=240)
    fig.savefig(OUT/"nav.pdf",metadata={"CreationDate":None})
    plt.close(fig)


def write_report(coverage, rules, summary, preds, seed_finance):
    f = summary.set_index(["period","model","mode"])
    p = preds.set_index(["period","pool"])
    core = [f.loc[("全期",pool,mode),"CR"] for pool in VARIANTS for mode in MODES]
    benchmark = f.loc[("全期","csi_all_share","index"),"CR"]
    tables = ["| 区间 | 选股范围 | 份额规则 | 累计收益 CR | 年化收益 AR | 夏普 SR | 最大回撤 MDD |",
              "|---|---|---|---:|---:|---:|---:|"]
    for period in ("全期","2024","2025","2026"):
        label = {"2024":"2024-11-13 起","2026":"2026 至 11-12"}.get(period,period)
        for pool in POOLS:
            for mode in (MODES if pool in VARIANTS else ["index"]):
                v = f.loc[(period,pool,mode)]
                tables.append(f"| {label} | {POOLS[pool]} | {MODES.get(mode,'基准')} | {v.CR:.2%} | "
                              f"{v.AR:.2%} | {v.SR:.3f} | {v.MDD:.2%} |")
    corr = ["| 区间 | 预测范围 | 信号日 | IC | ICIR | RankIC | RankICIR |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for period in ("全期","2026"):
        for pool in VARIANTS:
            v = p.loc[(period,pool)]
            corr.append(f"| {period} | {POOLS[pool]} | {int(v.sessions)} | {v.IC:.4f} | "
                        f"{v.ICIR:.4f} | {v.RankIC:.4f} | {v.RankICIR:.4f} |")
    seeds = seed_finance[seed_finance.period.eq("全期")].set_index(["seed","model","mode"])
    by_seed = ["| 种子 | 全 A 连续收益 | 全 A 整手收益 | 沪深 300 连续收益 | 沪深 300 整手收益 |",
               "|---:|---:|---:|---:|---:|"]
    for seed in CFG["seeds"]:
        values = [f"{seeds.loc[(seed,pool,mode),'CR']:.2%}" for pool in VARIANTS for mode in MODES]
        by_seed.append("| "+" | ".join([str(seed),*values])+" |")
    alt = max(abs(delta) for r in rules.values() for delta in r["terminal_alt_nav_delta"].values())
    stale = max(item["weight"] for mode in MODES for item in rules[f"all_a_{mode}"]["end_stale_exposure"].values())
    stress = {
        mode:np.mean([(1+seeds.loc[(s,"all_a",mode),"CR"])*(1-rules[f"all_a_{mode}"]
                      ["end_stale_exposure"][str(s)]["weight"])-1 for s in CFG["seeds"]])
        for mode in MODES
    }
    compare_bars = sum(c["missing_before_cutoff"] for c in coverage["coverage"])
    cutoff_bars = sum(c["missing"] for c in coverage["coverage"])-compare_bars
    paragraphs = [
        "# FactorVAE 沪深全 A 选股回测",
        f"2024-11-13 至 2026-11-12，沪深全 A 选股五种子平均扣费收益为 **{core[0]:.2%}**（连续份额）和 **{core[1]:.2%}**（100 股整手）。同权重沪深 300 选股分别为 **{core[2]:.2%}** 和 **{core[3]:.2%}**，同期中证全指价格指数为 **{benchmark:.2%}**。",
        "![全 A 与沪深 300 选股净值](results/all_a/nav.png)",
        "图中的策略净值为五个独立账户逐日平均，蓝色阴影为全 A 五个种子的净值范围。下表各指标先逐种子计算，再取均值。",
        "\n".join(tables),
        "## 预测与种子结果",
        "两组使用同一批 8 年训练的固定权重。全 A 与沪深 300 的 IC 按各自股票截面计算。ICIR 与 RankICIR 使用总体标准差，未年化。",
        "\n".join(corr),
        "\n".join(by_seed),
        "## 成交口径",
        f"全 A 指沪深 A 股，股票须在截至信号日的连续 20 个交易日都有有效行情，样本中共有 {rules['all_a_fractional']['covered_codes']:,} 个代码进入过候选范围。两组均使用 Qlib Top 50、每日计划替换最多 5 只，按下一交易日收盘成交，并从 100 万元开始。买入 0.025%，卖出 0.075%，无单笔最低费用。整手组按 100 股交易，公司行动按复权对应的权益差额以现金结算。",
        f"2024–2025 年使用原历史面板的涨跌停数据，2026 年使用补取的课程涨跌停价。底层全市场行情面板内，样本末日前有 {compare_bars} 条有成交的股票日缺少有效限价，末日有 {cutoff_bars:,} 条。主结果用日内高低价保守处理缺失方向。放开这些不确定方向对单一种子期末净值的最大改变量为 {alt*100:.4f} 个百分点。",
        f"全 A 期末持仓中，最近 20 个交易日一直缺少报价的股票占单一种子净值至多 {stale:.2%}。主结果沿用最近可用报价。若把这些仓位在期末全部按零估值，五种子平均累计收益为 **{stress['fractional']:.2%}**（连续份额）与 **{stress['lots']:.2%}**（100 股整手）。",
        f"市场基准使用中证指数官方的中证全指与沪深 300 价格指数收盘，以回测首日收盘归一。[中证全指行情]({INDEX_URL})",
        "[逐日净值](results/all_a/nav.csv) · [投资指标](results/all_a/financial_metrics.csv) · [预测指标](results/all_a/prediction_metrics.csv) · [结果 PDF 图](results/all_a/nav.pdf) · [8 年模型训练与验证记录](FactorVAE原版长度回测.md)",
    ]
    (ROOT/"FactorVAE全A选股回测.md").write_text("\n\n".join(paragraphs)+"\n",encoding="utf-8")


def main(benchmark_file):
    source = ROOT/"results/long_window"
    reference = pd.read_csv(source/"nav.csv",parse_dates=["date"]).set_index("date")
    dates = reference.index
    index = pd.DataFrame(json.loads(benchmark_file.read_text(encoding="utf-8"))["data"])
    if len(index)!=485 or set(index.indexCode)!={"000985"}:
        raise ValueError("Wrong benchmark code or coverage")
    index["date"] = pd.to_datetime(index.tradeDate,format="%Y%m%d")
    series = index.set_index("date",verify_integrity=True).close.sort_index()
    pd.testing.assert_index_equal(series.index,dates)
    idx_close = series.to_numpy(dtype=float)
    if not np.all(np.isfinite(idx_close)&(idx_close>0)):
        raise ValueError("Index calendar does not cover the two-year test")
    nav = pd.DataFrame({"csi_all_share":idx_close/idx_close[0],"csi300_index":reference.csi300},index=dates)
    pd.DataFrame({"date":dates,"close":idx_close}).to_csv(OUT/"csi_all_share_close.csv",index=False)
    coverage = json.loads((CACHE/"execution_audit.json").read_text())
    metrics, forecasts, rules = [], [], {}
    old_versions = digest(source/"long_fractional/versions.json")
    for pool,modes in VARIANTS.items():
        for mode,folder in modes.items():
            path = OUT/folder
            name = f"{pool}_{mode}"
            rules[name] = json.loads((path/"execution.json").read_text())
            r = rules[name]
            assert (r["pool"],r["execution_flags_sha256"],r["trade_unit"],r["open_cost"],r["close_cost"])==(
                pool,coverage["flags_sha256"],100 if mode=="lots" else None,.00025,.00075)
            assert digest(path/"versions.json")==old_versions
            cols = []
            for seed in CFG["seeds"]:
                table = pd.read_csv(path/f"nav_{seed}.csv",parse_dates=["date"]).set_index("date")
                pd.testing.assert_index_equal(table.index,dates)
                np.testing.assert_allclose((1+table.net).cumprod(),table.nav,atol=2e-11,rtol=0)
                key = f"{name}_{seed}"
                nav[key] = table.nav
                cols.append(key)
                metrics.extend(dict(mode=mode,**entry) for entry in financial(table.nav.to_numpy(),dates,pool,seed))
                file = f"prediction_{seed}.csv"
                assert digest(path/file)==digest(source/"long_fractional"/file)
                if mode=="fractional":
                    daily = pd.read_csv(path/file,parse_dates=["date"]).set_index("date")
                    pair = daily[[f"{pool}_IC",f"{pool}_RankIC"]].reindex(dates)
                    pair.columns = ["IC","RankIC"]
                    forecasts.extend(prediction_metrics(pair,dates,"FactorVAE",pool,1,seed))
            nav[name] = nav[cols].mean(axis=1)
    seed_metrics = pd.DataFrame(metrics)
    summary = seed_metrics.drop(columns="seed").groupby(["period","model","mode"],as_index=False).mean(numeric_only=True)
    for v in summary[summary.period.eq("全期")].itertuples(index=False):
        np.testing.assert_allclose(v.CR,nav[f"{v.model}_{v.mode}"].iloc[-1]-1,atol=1e-12)
    for key in ("csi_all_share","csi300_index"):
        rows = pd.DataFrame(financial(nav[key].to_numpy(),dates,key)).drop(columns="seed").assign(mode="index")
        summary = pd.concat([summary,rows],ignore_index=True)
    seeds_ic = pd.DataFrame(forecasts)
    preds = seeds_ic.drop(columns="seed").groupby(["period","model","pool","horizon"],as_index=False).mean(numeric_only=True)
    preds["sessions"] = preds.sessions.astype(int)
    summary["sessions"] = summary.sessions.astype(int)
    nav.to_csv(OUT/"nav.csv")
    seed_metrics.to_csv(OUT/"financial_by_seed.csv",index=False)
    summary.to_csv(OUT/"financial_metrics.csv",index=False)
    seeds_ic.to_csv(OUT/"prediction_by_seed.csv",index=False)
    preds.to_csv(OUT/"prediction_metrics.csv",index=False)
    plot(nav)
    write_report(coverage,rules,summary,preds,seed_metrics)
    save_json(OUT/"provenance.json",dict(execution_coverage=coverage,execution=rules,versions_sha256=old_versions,
              bench_all_share_sha256=digest(benchmark_file),bench_all_share_url=INDEX_URL,
              bench_csi300_nav_sha256=digest(source/"nav.csv"),server_archive_sha256=digest(CACHE/"result.tgz"),
              sha256={f.relative_to(OUT).as_posix():digest(f) for f in sorted(OUT.rglob("*"))
                      if f.is_file() and f.name!="provenance.json"}))
    print(summary[summary.period.isin(["全期","2026"])].to_string(index=False))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--benchmark",type=Path,default=CACHE/"csi_all_share_official.json")
    main(cli.parse_args().benchmark)
