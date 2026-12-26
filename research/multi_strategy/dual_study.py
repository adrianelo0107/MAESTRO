"""Compare two-signal portfolios in one account. Method choice uses only 2024–25."""
import json

import numpy as np
import pandas as pd

from unified_portfolio import ROOT, DUAL_RESULTS, LOOKBACK, daily_inputs, make_plan
from unified_optimizer import DIVIDEND_NOMINAL_GROSS, DUAL_METHODS
from daily_inputs import START, END, OUTPUT
from replay import load_panel, simulate
from report import validate, stats

LEDGERS = ROOT / "out/of1_dividend"
PERIODS = {"selection": (START, "2025-12-31"), "holdout": ("2026-01-01", END),
           "full": (START, END), "2024": (START, "2024-12-31"), "2025": ("2025-01-01","2025-12-31")}
LABELS = {"equal":"双信号排名等权", "markowitz":"均值–方差", "mv_cost":"均值–方差含成本",
          "core20":"红利20% 组内等权", "core35":"红利35% 组内等权",
          "core20_cost":"红利20% 组内成本优化", "core35_cost":"红利35% 组内成本优化",
          "of1_only":"仅 OF1 排名等权", "benchmark":"沪深300价格指数",
          "dividend_native":"红利增强原策略", "equal_gross48":"双信号等权（48%目标仓位）"}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def signal_profile(signals, calendar, returns):
    rows = []
    previous = {}
    prior_month = None
    for signal_day, scores in signals.items():
        idx = calendar.get_loc(signal_day)
        trade = calendar[idx+1]
        sources = {"of1": {s for s, v in scores.items() if v[0]},
                   "dividend": {s for s, v in scores.items() if v[1]}}
        trailing = returns.iloc[idx-LOOKBACK+1:idx+1].loc[:,list(scores)].std(ddof=1) * np.sqrt(252)
        row = dict(date=trade,signal_date=signal_day,union=len(scores),overlap=len(set.intersection(*sources.values())),
                   month_change=prior_month is not None and prior_month != trade[:7])
        for key, names in sources.items():
            prior = previous.get(key)
            row[key+"_count"] = len(names)
            row[key+"_retention"] = len(names & prior)/len(prior) if prior else np.nan
            row[key+"_median_vol"] = trailing.reindex(sorted(names)).median()
        rows.append(row)
        prior_month, previous = trade[:7], sources
    return pd.DataFrame(rows).set_index("date")


def replay_method(method, panel, scores_by_day, returns, calendar, codes, dates, ledger_dir, retain_lots):
    folder = ledger_dir / method
    plans = []

    def policy(index, held, equity):
        prior, trade = calendar[index:index+2]
        scores = scores_by_day[prior]
        names = sorted(set(scores) | set(held))
        prices = dict(zip(names,panel["marks"][index,codes.get_indexer(names)].astype(float)))
        window = returns.iloc[index-LOOKBACK+1:index+1].loc[:,names]
        plan = make_plan(trade,prior,scores,held,equity,prices,window,method,retain_lots=retain_lots)
        if method=="equal_gross48":
            assert sum(plan["weights"].values()) <= DIVIDEND_NOMINAL_GROSS + 1e-9
        plans.append(plan)
        return plan

    simulate("unified","csi300",panel,None,output_dir=folder,portfolio_policy=policy)
    daily, audit = validate("csi300","unified",panel,calendar,codes,dates,account_dir=folder)
    positions = pd.read_csv(folder/"positions.csv",dtype={"symbol":str})
    holdings = {day:p.set_index("symbol").eval("shares * mark") for day,p in positions.groupby("date")}
    fills = pd.read_csv(folder/"fills.csv",dtype={"symbol":str})
    buys = fills.loc[fills.net_quantity>0].groupby("date").symbol.agg(set)
    extra = []
    before = set()
    with (folder/"plans.jsonl").open("w",encoding="utf-8") as stream:
        for p in plans:
            day = p["trade_date"]
            stream.write(json.dumps(p,allow_nan=False)+"\n")
            values = holdings.get(day,pd.Series(dtype=float))
            after = set(values.index)
            scores = scores_by_day[p["signal_date"]]
            allowed = set(scores) if method!="of1_only" else {s for s,v in scores.items() if v[0]}
            core = {s for s,v in scores.items() if v[1]}
            carry = set(p["carry_only"])
            assert before == set(p["opening_symbols"]) and len(before-after)<=5 and len(after)<=30
            assert len(before-set(p["weights"]))<=5 and len(p["weights"])<=30
            assert buys.get(day,set())<=allowed and not carry & buys.get(day,set())
            assert set(p["weights"])-carry<=allowed and carry<=before
            div_value = values.reindex(sorted(after & core)).sum()
            extra.append((day,len(before-after),len(after & core),div_value/daily.loc[day,"equity"]))
            before = after
    style = pd.DataFrame(extra,columns=["date","exits","dividend_names","dividend_weight"]).set_index("date")
    style.to_csv(folder/"style.csv")
    audit.update(max_exits=int(style.exits.max()), max_names=int(daily.holdings.max()),
                 no_trade_days=int(daily.turnover.eq(0).sum()))
    return daily.join(style), audit


def replay_native_dividend(panel, signals, calendar, codes, dates, folder):
    monthly = pd.read_csv(OUTPUT/"dividend_monthly_csi300.csv",dtype=str,keep_default_na=False)
    monthly = monthly.set_index(["date","pool"],verify_integrity=True)
    simulate("dividend","csi300",panel,monthly,output_dir=folder)
    daily,audit = validate("csi300","dividend",panel,calendar,codes,dates,account_dir=folder)
    positions = pd.read_csv(folder/"positions.csv",dtype={"symbol":str})
    by_day = {day:group.set_index("symbol") for day,group in positions.groupby("date")}
    before = set()
    rows = []
    for day in dates:
        group = by_day.get(day)
        after = set(group.index) if group is not None else set()
        prior = calendar[calendar.get_loc(day)-1]
        nominated = {s for s,v in signals[prior].items() if v[1]}
        overlap = sorted(after & nominated)
        value = (group.loc[overlap,"shares"]*group.loc[overlap,"mark"]).sum() if overlap else 0.
        rows.append((day,len(before-after),len(overlap),value/daily.loc[day,"equity"]))
        before = after
    style = pd.DataFrame(rows,columns=["date","exits","dividend_names","dividend_weight"]).set_index("date")
    style.to_csv(folder/"style.csv")
    audit.update(max_exits=int(style.exits.max()),max_names=int(daily.holdings.max()),
                 no_trade_days=int(daily.turnover.eq(0).sum()))
    return daily.join(style),audit


def period_metrics(curves, accounts):
    rows = []
    for method, series in curves.items():
        for period,(lo,hi) in PERIODS.items():
            segment = series.loc[lo:hi]
            initial = series.loc[series.index<segment.index[0]].iloc[-1]
            row = dict(method=method,period=period,start=segment.index[0],end=segment.index[-1],**stats(segment,initial))
            if method in accounts:
                p = accounts[method].loc[segment.index]
                row.update(fees=p.fees.sum(),turnover=(p.turnover/p.equity).mean(),holdings=p.holdings.mean(),
                           exposure=(1-p.cash/p.equity).mean(),exits=p.exits.mean(),
                           dividend_weight=p.dividend_weight.mean(),dividend_names=p.dividend_names.mean())
            rows.append(row)
    return pd.DataFrame(rows)


def choose(metrics):
    development = metrics.loc[metrics.period.eq("selection") & metrics.method.isin(DUAL_METHODS)]
    if len(development)!=len(DUAL_METHODS):
        raise ValueError("Incomplete development-period results")
    return development.sort_values(["SR","MDD","turnover","method"],ascending=[False,True,True,True]).iloc[0].method


def paired_interval(curves, winner, comparator):
    # Circular moving-block bootstrap of paired daily net returns, fixed before comparison.
    period = curves[[winner,comparator]].pct_change().loc["2026-01-01":END].to_numpy()
    rng = np.random.default_rng(42)
    n = len(period)
    starts = rng.integers(n,size=(3000,(n+19)//20,1))
    index = ((starts+np.arange(20))%n).reshape(len(starts),-1)[:,:n]
    sample = period[index]
    spreads = (sample[:,:,0]-sample[:,:,1]).mean(axis=1)*252
    return dict(comparator=comparator,block_days=20,resamples=len(starts),
                annualized_mean_difference=float((period[:,0]-period[:,1]).mean()*252),
                interval_95=np.quantile(spreads,[.025,.975]).tolist())


def draw(curves,winner,result_dir):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei","SimHei","Noto Sans CJK SC"):
        if name in fonts:
            plt.rcParams["font.family"] = name
            break
    fig,axes = plt.subplots(1,2,figsize=(12,4.6),gridspec_kw={"width_ratios":[1.65,1]},layout="constrained")
    for ax,frame,title in [(axes[0],curves,"2024–2026 全期"),(axes[1],curves.loc["2025-12-31":],"2026 时间留出")]:
        frame = frame/frame.iloc[0]
        colors={"equal":"#41749C","mv_cost":"#B05E18","of1_only":"#756299","benchmark":"#4C535C"}
        if "dividend_native" in curves:
            colors.update(dividend_native="#8E2847",equal_gross48="#547B36")
        colors[winner]="#006A70"
        for method in dict.fromkeys([winner,*colors]):
            color=colors[method]
            ax.plot(pd.to_datetime(frame.index),frame[method],c=color,label=LABELS[method],
                    lw=2.2 if method==winner else 1.4,ls="--" if method=="benchmark" else "-")
        ax.set_title(title,loc="left")
        ax.set_xlim(pd.Timestamp(frame.index[0]),pd.Timestamp(frame.index[-1]))
        ax.grid(axis="y",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(axis="x",rotation=22)
        ax.set_ylabel("净值（区间起点 = 1）")
    axes[0].axvline(pd.Timestamp("2025-12-31"),ls=":",lw=1,color="gray")
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside upper center",ncol=3 if len(labels)>4 else 4,frameon=False)
    fig.savefig(result_dir/"nav.png",dpi=165)
    plt.close(fig)


def run(prior_execution=False):
    result_dir = DUAL_RESULTS/"prior_execution" if prior_execution else DUAL_RESULTS
    ledger_dir = LEDGERS/"prior_execution" if prior_execution else LEDGERS
    result_dir.mkdir(parents=True,exist_ok=True)
    ledger_dir.mkdir(parents=True,exist_ok=True)
    panel = load_panel(include_csi300=True)
    signals, returns = daily_inputs(panel)
    calendar,codes = pd.Index(panel["dates"]),pd.Index(panel["codes"])
    dates = calendar[(calendar>=START)&(calendar<=END)]
    profile = signal_profile(signals,calendar,returns)
    profile.to_csv(result_dir/"signals_by_day.csv")
    pd.DataFrame([(day,s,*v) for day,scores in signals.items() for s,v in scores.items()],
                 columns=["signal_date","symbol","of1","dividend"]).to_csv(ledger_dir/"candidates.csv",index=False)
    benchmark = pd.read_csv(OUTPUT/"benchmark_csi300.csv",index_col="date")["000300"]
    assert list(benchmark.index[1:])==list(dates)
    curves = pd.DataFrame({"benchmark":benchmark/benchmark.iloc[0]})
    accounts,audits = {},{}
    methods = (*DUAL_METHODS,"of1_only")
    if not prior_execution:
        methods += ("equal_gross48","dividend_native")
    for method in methods:
        print(method,flush=True)
        if method=="dividend_native":
            account,audits[method] = replay_native_dividend(panel,signals,calendar,codes,dates,ledger_dir/method)
        else:
            account,audits[method] = replay_method(method,panel,signals,returns,calendar,codes,dates,ledger_dir,not prior_execution)
        accounts[method] = account
        curves[method] = pd.concat([pd.Series([1.],index=curves.index[:1]),account.equity/1e6])
    assert not curves.isna().any().any()
    metrics = period_metrics(curves,accounts)
    winner = choose(metrics)
    comparator = "equal" if winner!="equal" else "mv_cost"
    write_json(result_dir/"selection.json",dict(method=winner,selection_end="2025-12-31",
               selection_metric="net Sharpe, then lower MDD, then lower turnover",eligible=DUAL_METHODS,
               holdout_difference=paired_interval(curves,winner,comparator)))
    write_json(result_dir/"audit.json",audits)
    curves.to_csv(result_dir/"nav.csv",index_label="date")
    metrics.to_csv(result_dir/"metrics.csv",index=False)
    draw(curves,winner,result_dir)
    print(metrics.loc[metrics.period.isin(["selection","holdout","full"]),["method","period","CR","SR","MDD","fees"]].to_string(index=False))
