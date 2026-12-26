"""Summarize five FactorVAE runs and an annual GRU replay under the course fees."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment import CFG, END, EXECUTION, ROOT, YEARS, digest, save_json

RESULTS = ROOT/"results"
GRU = ROOT.parent/"cross_sectional_gru"


def spans(index):
    return {"全期":np.arange(len(index)),**{str(year):np.flatnonzero(index.year==year) for year in YEARS}}


def financial(nav, dates, case, seed=""):
    metrics = []
    for period, loc in spans(dates).items():
        begin, end = loc[0], loc[-1]+1
        opening = nav[begin-1] if begin else 1.
        values = np.r_[opening,nav[begin:end]]
        daily = values[1:]/values[:-1]-1
        cumulative = values[-1]/opening-1
        metrics.append(dict(model=case,seed=seed,period=period,sessions=len(daily),
                            CR=cumulative,AR=np.expm1(np.log1p(cumulative)*252/len(daily)),
                            SR=np.sqrt(252)*daily.mean()/daily.std(ddof=1),
                            MDD=(1-values/np.maximum.accumulate(values)).max()))
    return metrics


def prediction_metrics(frame, dates, model, pool, horizon, seed=""):
    rows = []
    for p, loc in spans(dates).items():
        part = frame.iloc[loc]
        ic, rank = part.IC.dropna(), part.RankIC.dropna()
        if len(ic)!=len(rank):
            raise ValueError("Different prediction-metric sample sizes")
        rows.append(dict(model=model,seed=seed,pool=pool,horizon=horizon,period=p,sessions=len(ic),
                         IC=ic.mean(),ICIR=ic.mean()/ic.std(ddof=0),
                         RankIC=rank.mean(),RankICIR=rank.mean()/rank.std(ddof=0)))
    return rows


def plot(nav):
    dates = nav.index
    fig, axes = plt.subplots(2,1,figsize=(10.5,6.),sharex=True,sharey=True,layout="constrained")
    fig.suptitle("CUFEL fees | 2024–2026 daily backtest")
    for ax,suffix,title in zip(axes,("","_lots"),("Fractional shares","100-share lots")):
        keys = [f"seed_{seed}{suffix}" for seed in CFG["seeds"]]
        ax.fill_between(dates,nav[keys].min(axis=1),nav[keys].max(axis=1),color="#1e6496",alpha=.14,
                        linewidth=0,label="FactorVAE seed range")
        for key,name,color,style in [
            ("factorvae"+suffix,"FactorVAE (5-seed mean)","#1a5d99","-"),
            ("gru"+suffix,"Annual GRU","#b65a1e","-"),
            ("csi300","CSI 300 price index","#376749","--"),
        ]:
            ax.plot(dates,nav[key],label=name,color=color,linestyle=style,linewidth=1.6)
        ax.set(xlim=(dates[0],dates[-1]),ylabel="Net asset value",title=title)
        ax.grid(axis="y",color="#d5dadd",alpha=.8)
    axes[0].legend(loc="upper left",ncol=2,fontsize=8.5)
    fig.savefig(RESULTS/"course_fee_comparison.png",dpi=250)
    fig.savefig(RESULTS/"course_fee_comparison.pdf",metadata={"CreationDate":None})
    plt.close(fig)


def build_report(financials,predictions,versions,nav,old_nav,execution,gru_meta,lot_execution,gru_lot,cash_share):
    labels = {"FactorVAE":"FactorVAE 五种子均值","GRU":"年度重训 GRU","CSI300":"沪深 300 价格指数"}
    f = financials.set_index(["execution","period","model"]).sort_index()
    score = predictions.set_index(["period","model","pool"])
    full = f.loc[("fractional","全期")].CR
    whole = f.loc[("lots","全期")].CR
    recent = f.loc[("fractional","2026")].CR
    recent_lots = f.loc[("lots","2026")].CR
    rows = ["| 区间 | 组合 | 份额规则 | 累计收益 CR | 年化收益 AR | 夏普 SR | 最大回撤 MDD |",
            "|---|---|---|---:|---:|---:|---:|"]
    for period in ("全期",*map(str,YEARS)):
        for case,label in labels.items():
            methods = [("fractional","连续份额"),("lots","100 股整手")] if case!="CSI300" else [("fractional","指数")]
            for method,display in methods:
                v = f.loc[(method,period,case)]
                rows.append(f"| {period} | {label} | {display} | {v.CR:.2%} | {v.AR:.2%} | {v.SR:.3f} | {v.MDD:.2%} |")
    seed_rows = ["| 种子 | 2024 选中轮 | 2025 选中轮 | 2026 选中轮 | 连续全期 CR | 整手全期 CR | 连续 2026 CR | 整手 2026 CR |",
                 "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    seed = pd.read_csv(RESULTS/"metrics_by_seed.csv").set_index(["execution","seed","period"])
    for s in CFG["seeds"]:
        epochs = [str(r["best_epoch"]) for r in versions if r["seed"]==s]
        vals = [f"{seed.loc[(m,s,p),'CR']:.2%}" for p in ("全期","2026") for m in ("fractional","lots")]
        seed_rows.append("| " + " | ".join([str(s),*epochs,*vals]) + " |")
    dispersion = seed.xs("全期",level="period").groupby(level="execution").CR.std(ddof=1)
    pred_rows = ["| 区间 | 模型 | 评价股票池 | 预测期 | 信号日 | IC | ICIR | RankIC | RankICIR |",
                 "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for p in ("全期","2026"):
        for model,pool in (("FactorVAE","all_a"),("FactorVAE","csi300"),("GRU","csi300")):
            v = score.loc[(p,model,pool)]
            pred_rows.append(f"| {p} | {model} | {'沪深全 A' if pool=='all_a' else '沪深 300'} | {int(v.horizon)} 日 | "
                             f"{int(v.sessions)} | {v.IC:.4f} | {v.ICIR:.4f} | {v.RankIC:.4f} | {v.RankICIR:.4f} |")
    uncertainty = max(abs(x) for x in execution["terminal_alt_nav_delta"].values())
    uncertainty_lots = max(abs(x) for x in lot_execution["terminal_alt_nav_delta"].values())
    return "\n\n".join([
        "# FactorVAE 与年度重训 GRU 课程费率回测",
        f"2024-01-02 至 {END} 共 {len(nav)} 个交易日。连续份额下 FactorVAE 五种子扣费累计收益为 **{full.FactorVAE:.2%}**，年度重训 GRU 为 **{full.GRU:.2%}**。100 股整手下两者分别为 **{whole.FactorVAE:.2%}** 和 **{whole.GRU:.2%}**。同期沪深 300 价格指数为 **{full.CSI300:.2%}**。",
        f"2026 年截至 11 月 12 日，FactorVAE 在连续份额和整手下分别取得 **{recent.FactorVAE:.2%}** 与 **{recent_lots.FactorVAE:.2%}**，GRU 分别为 **{recent.GRU:.2%}** 与 **{recent_lots.GRU:.2%}**。同期沪深 300 为 **{recent.CSI300:.2%}**。",
        "![FactorVAE 五种子平均、年度重训 GRU 与沪深 300 净值线](results/course_fee_comparison.png)",
        "FactorVAE 蓝线为五个独立账户每日净值的算术均值，阴影为每日五个账户的最小至最大范围。表内 FactorVAE 指标先按种子计算再平均。收益为绝对扣费收益，按 252 日年化，夏普以零无风险利率为基准，最大回撤为正数。三条曲线均以 1 为初始基数，年度收益承接上一年末净值。",
        "\n".join(rows),
        "## 年度训练与五种子",
        "| 测试年 | 拟合权重的训练年 | 独立验证年 |\n|---|---|---|\n| 2024 | 2018–2022 | 2023 |\n| 2025 | 2019–2023 | 2024 |\n| 2026 至 11 月 12 日 | 2020–2024 | 2025 |",
        f"FactorVAE 对每个年度和种子独立训练，按上一年全 A 日均 RankIC 选择最佳权重。每年最多训练 20 轮，连续 4 轮未改善即停止。输入沿用原复现的 Qlib 20 个 Alpha158 字段、20 个交易日窗口与训练期中位数/MAD 标准化。标签从次日收盘开始计算，为 `close[t+2] / close[t+1] − 1`。每段保留最后两个交易日兑现标签。全期累计收益的种子间样本标准差，连续份额为 **{dispersion['fractional']:.2%}**，整手为 **{dispersion['lots']:.2%}**。",
        "\n".join(seed_rows),
        "## 执行口径",
        f"- 两套策略均用课程 SDK 的费用口径。买入佣金 **{EXECUTION['open_cost']:.3%}**，卖出佣金加印花税 **{EXECUTION['close_cost']:.3%}**，无最低费用。四组回放均从 **100 万元**开始，按次日收盘、T+1 和历史方向性涨跌停/停牌约束执行。\n"
        "- FactorVAE 沿用 Qlib TopkDropout，沪深 300 中目标持有 50 只，每日计划替换最多 5 只，按实际换出后可用现金和 95% 建仓参数分配给新买入股票。存量仓位随价格计值。2024 年首日使用前一交易日信号建仓，末日按持仓市值结算。\n"
        "- GRU 沿用原年度权重。每天在沪深 300 中按 5 日预测选 Top 30，次日收盘滚动一批，每批持有 5 个交易日。账户从首个信号日现金起步，样本末五日只处理到期批次。两种策略都跨年连续记账。\n"
        "- 整手组按未复权收盘价换算订单，买卖数量向下取至 100 股整数倍。资金不足一手的买单留现金。复权收益与原始持仓市值的差额以现金结算，持股数量仍按原始股数记账。这相当于把公司行动的价值按现金处理。GRU 按每个批次独立算可用资金与整手数量。\n"
        f"- 原年度 GRU 按买卖各 0.05% 的连续份额累计收益为 **{old_nav-1:.4%}**，改为课程费率后为 **{full.GRU:.4%}**。整手 GRU 样本末未退出的持仓合计占净值 **{gru_lot['end_overdue']:.2%}**。11 月 12 日采用日内极值处理缺失的正式涨跌停价，放开该日不确定成交后，连续和整手 FactorVAE 账户的最大期末净值变化分别为 **{uncertainty*100:.4f}** 和 **{uncertainty_lots*100:.4f} 个百分点**，两组 GRU 分别为 **{abs(gru_meta['terminal_alt_nav_delta'])*100:.4f}** 和 **{abs(gru_lot['terminal_alt_nav_delta'])*100:.4f} 个百分点**。",
        "FactorVAE 保留 Qlib 复权日线和 Alpha158，GRU 按原日线与 2026 年项目分钟聚合行情打分。两套模型的预测期限、特征和持仓规则共同影响结果。市场曲线使用沪深 300 价格指数收盘点位，两组均按信号日历史成分股选股。[指数行情](https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=000300&startDate=20240102&endDate=20261112) · [原 FactorVAE 复现代码](upstream/code/evaluate.py)",
        f"全期日均现金比例，FactorVAE 从连续份额的 **{cash_share['factorvae']:.2%}** 变为整手下的 **{cash_share['factorvae_lots']:.2%}**，GRU 从 **{cash_share['gru']:.2%}** 变为 **{cash_share['gru_lots']:.2%}**。整手结果对应本次 100 万元初始资金。",
        "## 预测指标",
        "IC 和 RankIC 都先按日计算。ICIR 和 RankICIR 用日度相关系数的均值除以总体标准差，未年化。FactorVAE 为五个种子的指标均值。每年的末尾缺少本段内可兑现标签的 FactorVAE 信号不计入相关系数，仍可供下一交易日组合执行。",
        "\n".join(pred_rows),
        "[完整投资指标](results/financial_metrics.csv) · [逐种子指标](results/metrics_by_seed.csv) · [预测指标](results/prediction_metrics.csv) · [逐日净值](results/course_fee_nav.csv) · [净值图 PDF](results/course_fee_comparison.pdf) · [逐年与逐种子模型记录](results/seed_runs/versions.json)",
    ])+"\n"


def main():
    repo = RESULTS/"seed_runs"
    lot_repo = RESULTS/"lot_runs"
    execution = json.loads((repo/"execution.json").read_text())
    lot_execution = json.loads((lot_repo/"execution.json").read_text())
    versions = json.loads((repo/"versions.json").read_text())
    gru_meta = json.loads((RESULTS/"gru_course_execution.json").read_text())
    gru_lot = json.loads((RESULTS/"gru_lots_execution.json").read_text())
    assert {(r["year"],r["seed"]) for r in versions}=={(y,s) for y in YEARS for s in CFG["seeds"]}
    assert len(versions)==15 and execution["trade_unit"] is None
    assert (execution["open_cost"],execution["close_cost"],execution["min_cost"])==(gru_meta["buy_fee"],gru_meta["sell_fee"],0.)
    assert execution["price_limits_panel_sha256"]==gru_meta["panel_sha256"]
    assert versions==json.loads((lot_repo/"versions.json").read_text())
    assert lot_execution["trade_unit"]==gru_lot["trade_unit"]==EXECUTION["trade_unit"]
    assert lot_execution["account"]==gru_lot["cash"]==EXECUTION["account"]
    for key in execution.keys()-{"trade_unit","terminal_alt_nav_delta"}:
        assert execution[key]==lot_execution[key]
    old_path = GRU/"results/annual_nav.csv"
    assert digest(old_path)==gru_meta["published_nav_sha256"]
    old = pd.read_csv(old_path,parse_dates=["date"]).set_index("date")
    dates = old.index
    assert len(dates)==692 and dates.is_unique and dates[-1]==pd.Timestamp(END)
    nav = pd.DataFrame({"csi300":old.csi300},index=dates)
    gru = pd.read_csv(RESULTS/"gru_course_nav.csv",parse_dates=["date"]).set_index("date")
    whole_gru = pd.read_csv(RESULTS/"gru_lots_nav.csv",parse_dates=["date"]).set_index("date")
    pd.testing.assert_index_equal(gru.index,dates)
    pd.testing.assert_index_equal(whole_gru.index,dates)
    nav["gru"] = gru.nav
    nav["gru_lots"] = whole_gru.nav
    records, samples = [], []
    cash_share = {"factorvae":0.,"factorvae_lots":0.,"gru":float((gru.cash/gru.nav).mean()),
                  "gru_lots":float((whole_gru.cash/whole_gru.nav).mean())}
    for seed in CFG["seeds"]:
        book = pd.read_csv(repo/f"nav_{seed}.csv",parse_dates=["date"]).set_index("date")
        lot_book = pd.read_csv(lot_repo/f"nav_{seed}.csv",parse_dates=["date"]).set_index("date")
        pd.testing.assert_index_equal(book.index,dates)
        pd.testing.assert_index_equal(lot_book.index,dates)
        nav[f"seed_{seed}"] = book.nav
        nav[f"seed_{seed}_lots"] = lot_book.nav
        cash_share["factorvae"] += (book.cash/book.account).mean()/len(CFG["seeds"])
        cash_share["factorvae_lots"] += (lot_book.cash/lot_book.account).mean()/len(CFG["seeds"])
        for mode, accounting in (("fractional",book),("lots",lot_book)):
            records.extend(dict(execution=mode,**r) for r in financial(accounting.nav.to_numpy(),dates,"FactorVAE",seed))
        assert digest(repo/f"prediction_{seed}.csv")==digest(lot_repo/f"prediction_{seed}.csv")
        daily = pd.read_csv(repo/f"prediction_{seed}.csv",parse_dates=["date"]).set_index("date")
        assert daily.index.is_unique and daily.index.isin(dates).all() and len(daily)==686
        for pool in ("all_a","csi300"):
            corr = daily[[pool+"_IC",pool+"_RankIC"]].copy().reindex(dates)
            corr.columns = ["IC","RankIC"]
            samples.extend(prediction_metrics(corr,dates,"FactorVAE",pool,1,seed))
    seed_columns = [f"seed_{seed}" for seed in CFG["seeds"]]
    nav["factorvae"] = nav[seed_columns].mean(axis=1)
    nav["factorvae_lots"] = nav[[key+"_lots" for key in seed_columns]].mean(axis=1)
    seed = pd.DataFrame(records)
    seed.to_csv(RESULTS/"metrics_by_seed.csv",index=False)
    mean = seed.drop(columns="seed").groupby(["execution","period","model"],sort=False,as_index=False).mean(numeric_only=True)
    refs = []
    for mode,key in (("fractional","gru"),("lots","gru_lots")):
        refs.extend(dict(execution=mode,**r) for r in financial(nav[key].to_numpy(),dates,"GRU"))
    refs.extend(dict(execution="fractional",**r) for r in financial(nav.csi300.to_numpy(),dates,"CSI300"))
    metrics = pd.concat([mean,pd.DataFrame(refs).drop(columns="seed")],ignore_index=True)
    for _,sub in metrics[metrics.model.ne("FactorVAE")].groupby(["model","execution"]):
        y = sub.loc[sub.period!="全期","CR"]
        n = sub.loc[sub.period=="全期","CR"].item()
        np.testing.assert_allclose((1+y).prod()-1,n,atol=1e-12)
    np.testing.assert_allclose(mean.loc[mean.period=="全期","CR"],nav[["factorvae","factorvae_lots"]].iloc[-1]-1,atol=1e-12)
    metrics["sessions"] = metrics.sessions.astype(int)
    metrics.to_csv(RESULTS/"financial_metrics.csv",index=False)
    gru_daily = pd.read_csv(GRU/"results/annual_daily_ic.csv",parse_dates=["date"]).set_index("date")
    pd.testing.assert_index_equal(gru_daily.index,dates)
    signals = gru_daily[["annual_IC","annual_RankIC"]].rename(columns={"annual_IC":"IC","annual_RankIC":"RankIC"})
    gru_predictions = prediction_metrics(signals,dates,"GRU","csi300",5)
    factor = pd.DataFrame(samples)
    factor.to_csv(RESULTS/"prediction_by_seed.csv",index=False)
    avg = factor.drop(columns="seed").groupby(["period","model","pool","horizon"],sort=False,as_index=False).mean(numeric_only=True)
    predictions = pd.concat([avg,pd.DataFrame(gru_predictions).drop(columns="seed")],ignore_index=True)
    predictions["sessions"] = predictions.sessions.astype(int)
    predictions.to_csv(RESULTS/"prediction_metrics.csv",index=False)
    nav.to_csv(RESULTS/"course_fee_nav.csv",index_label="date")
    plot(nav)
    report = build_report(metrics,predictions,versions,nav,old.annual.iloc[-1],execution,gru_meta,lot_execution,gru_lot,cash_share)
    (ROOT/"课程费率对照回测.md").write_text(report,encoding="utf-8")
    save_json(RESULTS/"provenance.json",dict(factorvae=execution,gru=gru_meta,factorvae_lots=lot_execution,gru_lots=gru_lot,
              cash_share=cash_share,lot_valuation="fixed raw share counts, cash-settled adjustment value",
              archive_sha256={name:digest(ROOT/"artifacts"/name) for name in ("training.tgz","model_backup.tar","course_results.tgz","course_lots.tgz")
                              if (ROOT/"artifacts"/name).is_file()},
              sources={path.name:digest(path) for path in sorted(ROOT.glob("*.py"))},
              outputs={str(path.relative_to(RESULTS).as_posix()):digest(path) for path in sorted(RESULTS.rglob("*"))
                       if path.is_file() and path.name!="provenance.json"}))
    print(metrics.to_string(index=False))


if __name__=="__main__":
    main()
