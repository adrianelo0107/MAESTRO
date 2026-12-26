"""Compare the fixed FactorVAE with the annual variant over the same dates."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from compare import financial, prediction_metrics
from experiment import CFG, EXECUTION, ROOT, digest, save_json

OUT = ROOT/"results/long_window"
CACHE = ROOT/"artifacts/long_window"
START, END = "2024-11-13", "2026-11-12"
MODEL = {"long":"8 年训练固定模型","annual":"5 年训练年度模型","csi300":"沪深 300 价格指数"}
MODES = {"fractional":"连续份额","lots":"100 股整手"}
POOLS = {"all_a":"沪深全 A","csi300":"沪深 300 成分"}
PERIOD = {"全期":"全期","2024":"2024-11-13 起","2025":"2025","2026":"2026 至 11-12"}
PRED = ["IC","ICIR","RankIC","RankICIR"]


def plot(nav):
    fig,axes = plt.subplots(2,1,figsize=(10.2,5.7),sharex=True,sharey=True,layout="constrained")
    fig.suptitle("FactorVAE | Nov 2024 to Nov 2026")
    for ax,(mode,title) in zip(axes,[("fractional","Fractional shares"),("lots","100-share lots")]):
        paths = nav[[f"long_{mode}_{s}" for s in CFG["seeds"]]]
        ax.fill_between(nav.index,paths.min(axis=1),paths.max(axis=1),color="#24629a",alpha=.14,
                        linewidth=0,label="Fixed model seed range")
        for key,label,color,style in [
            ("long_"+mode,"8-year fit, fixed","#1c5d97","-"),
            ("annual_"+mode,"5-year fit, annual","#a95722","-"),
            ("csi300","CSI 300 price index","#3a7456","--"),
        ]:
            ax.plot(nav.index,nav[key],label=label,color=color,linestyle=style,linewidth=1.55)
        ax.set(xlim=(nav.index[0],nav.index[-1]),ylabel="Net asset value",title=title)
        ax.grid(axis="y",alpha=.28)
    axes[0].legend(ncol=2,fontsize=8.5)
    fig.savefig(OUT/"nav.png",dpi=250)
    fig.savefig(OUT/"nav.pdf",metadata={"CreationDate":None})
    plt.close(fig)


def report(nav, investments, forecasts, split, versions, per_seed, forecast_seeds):
    f = investments.set_index(["period","model","mode"])
    p = forecasts.set_index(["period","sample","model","pool"])
    cs = p.loc[("全期","matched","long","csi300")]
    prev_cs = p.loc[("全期","matched","annual","csi300")]
    all_a = p.loc[("全期","matched","long","all_a")]
    prev_a = p.loc[("全期","matched","annual","all_a")]
    frac, lots = [f.loc[("全期","long",mode)] for mode in MODES]
    market = f.loc[("全期","csi300","fractional")]
    recent = [f.loc[("2026",model,mode),"CR"] for model in ("long","annual") for mode in MODES]
    recent_market = f.loc[("2026","csi300","fractional"),"CR"]
    sections = ["# FactorVAE 原版长度重训与近两年回测",
                f"测试从 {START} 至 {END}，共 {len(nav)} 个交易日。五种子 8 年训练模型在共同信号日的沪深 300 RankIC 为 **{cs.RankIC:.4f}**，5 年训练年度版为 **{prev_cs.RankIC:.4f}**。全 A RankIC 分别为 **{all_a.RankIC:.4f}** 和 **{prev_a.RankIC:.4f}**。",
                f"8 年训练模型连续份额扣费累计收益 **{frac.CR:.2%}**，100 股整手累计收益 **{lots.CR:.2%}**，同期沪深 300 价格指数 **{market.CR:.2%}**。",
                f"2026 年截至 11 月 12 日，固定模型在连续份额与整手下分别为 **{recent[0]:.2%}** 和 **{recent[1]:.2%}**，年度模型分别为 **{recent[2]:.2%}** 和 **{recent[3]:.2%}**，同期沪深 300 为 **{recent_market:.2%}**。",
                "![固定模型、年度重训模型及沪深 300 净值对照](results/long_window/nav.png)",
                "两种成交口径分别展示五个独立账户的平均净值。蓝色阴影是 8 年模型的五种子净值范围。表内策略指标先逐种子计算，再取算术平均。",
                "## 训练与样本"]
    rows = ["| 阶段 | 日历区间 | 有效信号日 | 最后标签兑现日 |","|---|---|---:|---|"]
    for key,name in [("train","训练"),("valid","验证"),("test","测试")]:
        begin,end = split["splits"][key]
        d = split["days"][key]
        rows.append(f"| {name} | {begin} 至 {end} | {d['count']:,} | {d['last_label']} |")
    sections.extend(["\n".join(rows),
        f"种子 42–46 各拟合一次，按验证期全 A 日均 RankIC 选轮，整个测试期使用同一套权重。Alpha158 特征、20 日窗口和原有早停规则沿用原版。标签为次日收盘至下下个交易日收盘的收益率，每段最后两日留给标签兑现，{split['trading_signal_start']} 的信号用于首日建仓。年度模型沿用各年权重，在同一首日重建现金账户，并按原年度边界切换权重。"])
    rows = ["| 种子 | 选中轮 / 实际轮 | 验证全 A RankIC | 测试全 A RankIC | 测试沪深 300 RankIC | 连续份额 CR | 整手 CR |",
            "|---:|---:|---:|---:|---:|---:|---:|"]
    seed_r = per_seed.set_index(["period","model","mode","seed"])
    seed_p = forecast_seeds.set_index(["period","sample","model","pool","seed"])
    for v in versions:
        s = v["seed"]
        a,c = [seed_p.loc[("全期","native","long",pool,s),"RankIC"] for pool in POOLS]
        rf,rl = [seed_r.loc[("全期","long",mode,s),"CR"] for mode in MODES]
        rows.append(f"| {s} | {v['best_epoch']} / {v['epochs']} | {v['valid_rank_ic']:.4f} | {a:.4f} | {c:.4f} | {rf:.2%} | {rl:.2%} |")
    sections.extend(["\n".join(rows),"## 预测指标",
        f"IC 和 RankIC 按日计算，ICIR 和 RankICIR 用日度相关系数的均值除以总体标准差，未年化。8 年模型有 {split['days']['test']['count']} 个有效信号日，共同样本有 {int(cs.sessions)} 日。差额来自年度版在各年末保留两个交易日兑现标签。"])
    rows = ["| 区间 | 样本 | 模型 | 股票池 | 信号日 | IC | ICIR | RankIC | RankICIR |",
            "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for period in PERIOD:
        cases = [("native","long","完整样本")]
        if period=="全期":
            cases += [("matched","long","共同信号日"),("matched","annual","共同信号日")]
        for sample,model,label in cases:
            for pool,cn in POOLS.items():
                r = p.loc[(period,sample,model,pool)]
                metrics = " | ".join(f"{r[k]:.4f}" for k in PRED)
                rows.append(f"| {PERIOD[period]} | {label} | {MODEL[model]} | {cn} | {int(r.sessions)} | {metrics} |")
    sections.extend(["\n".join(rows),"## 投资指标",
        "两个模型均在信号日历史沪深 300 成分内选 Top 50，每日计划替换最多 5 只，次日收盘成交，跨年持续持仓。账户从 100 万元开始，买入 0.025%、卖出 0.075%，无单笔最低费用。整手组按 100 股交易，复权权益调整以现金结算。AR 和 SR 按 252 个交易日年化。"])
    rows = ["| 区间 | 组合 | 份额 | 累计收益 CR | 年化收益 AR | 夏普 SR | 最大回撤 MDD |",
            "|---|---|---|---:|---:|---:|---:|"]
    for period in PERIOD:
        for model,cn in MODEL.items():
            modes = MODES if model!="csi300" else {"fractional":"指数"}
            for mode,label in modes.items():
                r = f.loc[(period,model,mode)]
                rows.append(f"| {PERIOD[period]} | {cn} | {label} | {r.CR:.2%} | {r.AR:.2%} | {r.SR:.3f} | {r.MDD:.2%} |")
    sections.extend(["\n".join(rows),
        "两个方案同时改变了训练窗口和更新频率。净值曲线与收益表反映两套方案的总体差异。",
        "[逐日净值](results/long_window/nav.csv) · [预测指标](results/long_window/prediction_metrics.csv) · [投资指标](results/long_window/financial_metrics.csv) · [净值图 PDF](results/long_window/nav.pdf) · [五种子训练记录](results/long_window/long_fractional/versions.json)"])
    (ROOT/"FactorVAE原版长度回测.md").write_text("\n\n".join(sections)+"\n",encoding="utf-8")


def main():
    split = json.loads((OUT/"split.json").read_text())
    versions = json.loads((OUT/"long_fractional/versions.json").read_text())
    assert [v["seed"] for v in versions]==CFG["seeds"]
    assert split["splits"]["test"]==[START,END] and split["days"]["test"]["count"]==483
    benchmark_file = ROOT.parent/"cross_sectional_gru/results/annual_nav.csv"
    history = pd.read_csv(benchmark_file,parse_dates=["date"]).set_index("date")
    benchmark = history.csi300.loc[START:END]
    assert len(benchmark)==485 and benchmark.index.is_unique
    dates = benchmark.index
    nav = pd.DataFrame({"csi300":benchmark/benchmark.iloc[0]})
    returns, signals, audits = [], {}, {}
    for model in ("long","annual"):
        for mode in MODES:
            variant = f"{model}_{mode}"
            source = OUT/variant
            rules = json.loads((source/"execution.json").read_text())
            audits[variant] = rules
            assert (rules["account"],rules["open_cost"],rules["close_cost"],rules["min_cost"],rules["trade_unit"])==(
                EXECUTION["account"],EXECUTION["open_cost"],EXECUTION["close_cost"],0.,100 if mode=="lots" else None)
            baseline = OUT/f"{model}_fractional"
            assert digest(source/"versions.json")==digest(baseline/"versions.json")
            columns = []
            for s in CFG["seeds"]:
                book = pd.read_csv(source/f"nav_{s}.csv",parse_dates=["date"]).set_index("date")
                pd.testing.assert_index_equal(book.index,dates)
                np.testing.assert_allclose((1+book.net).cumprod(),book.nav,rtol=0,atol=2e-11)
                col = f"{variant}_{s}"
                columns.append(col)
                nav[col] = book.nav
                returns.extend(dict(mode=mode,**r) for r in financial(book.nav.to_numpy(),dates,model,s))
                file = f"prediction_{s}.csv"
                if mode=="lots":
                    assert digest(source/file)==digest(baseline/file)
                else:
                    daily = pd.read_csv(source/file,parse_dates=["date"]).set_index("date")
                    assert daily.index.is_unique and daily.index.isin(dates).all()
                    signals[model,s] = daily
            nav[variant] = nav[columns].mean(axis=1)
    per_seed = pd.DataFrame(returns)
    investments = per_seed.drop(columns="seed").groupby(["period","model","mode"],as_index=False).mean(numeric_only=True)
    for r in investments[investments.period.eq("全期")].itertuples(index=False):
        np.testing.assert_allclose(r.CR,nav[f"{r.model}_{r.mode}"].iloc[-1]-1,atol=1e-12)
    investments = pd.concat([investments,pd.DataFrame(financial(nav.csi300.to_numpy(),dates,"csi300"))
                            .drop(columns="seed").assign(mode="fractional")],ignore_index=True)
    investments["sessions"] = investments.sessions.astype(int)
    shared = dates
    for daily in signals.values():
        shared = shared.intersection(daily.index)
    forecasts = []
    for (model,s),daily in signals.items():
        assert len(daily)==(483 if model=="long" else len(shared))
        for pool in POOLS:
            for sample,source in [("native",daily),("matched",daily.loc[shared])]:
                corr = source[[pool+"_IC",pool+"_RankIC"]].reindex(dates)
                corr.columns = ["IC","RankIC"]
                forecasts.extend(dict(sample=sample,**r) for r in prediction_metrics(corr,dates,model,pool,1,s))
    details = pd.DataFrame(forecasts)
    predictions = details.drop(columns="seed").groupby(["period","sample","model","pool","horizon"],as_index=False).mean(numeric_only=True)
    predictions["sessions"] = predictions.sessions.astype(int)
    nav.to_csv(OUT/"nav.csv")
    per_seed.to_csv(OUT/"financial_by_seed.csv",index=False)
    investments.to_csv(OUT/"financial_metrics.csv",index=False)
    details.to_csv(OUT/"prediction_by_seed.csv",index=False)
    predictions.to_csv(OUT/"prediction_metrics.csv",index=False)
    plot(nav)
    report(nav,investments,predictions,split,versions,per_seed,details)
    save_json(OUT/"provenance.json",dict(source_sha256=digest(CACHE/"source.tgz"),
              checkpoint_archive_sha256=digest(CACHE/"models.tar"),results_archive_sha256=digest(CACHE/"outputs.tgz"),
              benchmark_reference_sha256=digest(benchmark_file),scoring_days=dict(native=483,matched=len(shared)),
              execution=audits,inputs=split["splits"],
              code={name:digest(ROOT/name) for name in ("compare_long_window.py","backtest.py","train_annual.py","train_long_window.py","prepare_annual.py")},
              output_sha256={str(file.relative_to(OUT).as_posix()):digest(file) for file in sorted(OUT.rglob("*"))
                             if file.is_file() and file.name!="provenance.json"}))
    print(investments[investments.period.eq("全期")].to_string(index=False))
    print(predictions[(predictions.period=="全期") & (predictions["sample"]=="matched")].to_string(index=False))


if __name__=="__main__":
    main()
