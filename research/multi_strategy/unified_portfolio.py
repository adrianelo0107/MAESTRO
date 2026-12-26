"""Build or replay the OF1 and dividend portfolio with one CUFEL account."""
import argparse
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"research/universe_backtest"))
sys.path.insert(0,str(ROOT/"submission"))
from allocation import unified_targets
from unified_optimizer import DUAL_METHODS, LOOKBACK, candidate_scores, construct, dual_scores

OUT=ROOT/"out/unified_portfolio"
RESULTS=Path(__file__).resolve().parent/"results/unified"
DUAL_RESULTS=RESULTS.parent/"of1_dividend"


def make_plan(trade_day, signal_day, scores, held, equity, prices, returns, method, *, retain_lots=True):
    if (date.fromisoformat(trade_day)<=date.fromisoformat(signal_day)
            or len(returns)!=LOOKBACK or str(returns.index[-1])!=signal_day
            or not returns.index.is_monotonic_increasing or not returns.index.is_unique
            or any(type(q) is not int or q<=0 for q in held.values())):
        raise ValueError("Invalid closing positions or dated risk history")
    weights,carry=construct(scores,held,equity,prices,returns,method)
    packet=dict(version=1,mode="unified",method=method,signal_date=signal_day,trade_date=trade_day,
                opening_symbols=sorted(held),carry_only=carry,weights=weights)
    if retain_lots:
        packet["retain_lots"]=True
    unified_targets(packet,trade_day,signal_day)
    return packet


def external_plan(snapshot,method,legacy=False):
    """Upstream provides dated rankings, a reconciled account and trailing adjusted daily returns."""
    prior=snapshot["signal_date"]
    sources = ("of1","market","account","master") if legacy else ("of1","market","account")
    for key in sources:
        if snapshot[key]["as_of"]!=prior:
            raise ValueError(f"Wrong as-of date for {key}")
    trade=snapshot["trade_date"]
    dividend=snapshot["dividend"]
    if (dividend["as_of"]>prior or dividend["as_of"]>=dividend["effective_trade_date"]
            or dividend["effective_trade_date"][:7]!=trade[:7] or dividend["effective_trade_date"]>trade
            or len(set(dividend["candidates"]))>8):
        raise ValueError("Wrong monthly dividend vintage")
    market=snapshot["market"];account=snapshot["account"]
    ranks = snapshot["of1"]["rankings"]
    scores = (candidate_scores(ranks,snapshot["master"]["top30"],dividend["candidates"]) if legacy
              else dual_scores(ranks,dividend["candidates"]))
    active=set(market["eligible"])
    scores={s:v for s,v in scores.items() if s in active}
    returns=pd.DataFrame(market["returns"],index=market["dates"],dtype=float)
    return make_plan(trade,prior,scores,account["shares"],account["equity"],market["prices"],returns,method,retain_lots=not legacy)


def archived_snapshot(trade, account, legacy=False):
    """Prepare the ordinary daily input schema from the local archives and supplied closing account."""
    from daily_inputs import OUTPUT
    from replay import load_panel
    panel=load_panel(include_csi300=True)
    calendar=pd.Index(panel["dates"]);symbols=pd.Index(panel["codes"])
    i=calendar.get_loc(trade)
    if i<LOOKBACK:
        raise ValueError("Not enough observed history")
    prior=calendar[i-1]
    if account["as_of"]!=prior:
        raise ValueError("Closing account is for a different trading session")
    source=ROOT/"strategies/cross_sectional_of1/results"
    ranks=[]
    for seed in range(42,47):
        frame=pd.read_parquet(source/f"signals_{seed}.parquet",filters=[("date","=",prior)])
        ranks.append(frame.sort_values(["score","ticker"],ascending=[False,True]).ticker.str[2:].tolist())
    monthly=pd.read_csv(OUTPUT/"dividend_monthly_csi300.csv",dtype=str,keep_default_na=False)
    current=monthly.loc[monthly.date.str.startswith(trade[:7]) & monthly.date.le(trade)].iloc[-1]
    dividend=sorted({s for group in (current.low,current.value) for s in group.split(",") if s})
    extra = {}
    scores = dual_scores(ranks,dividend)
    if legacy:
        master=pd.read_csv(OUTPUT/"master_csi300.csv",index_col="date").loc[prior,"stocks"].split(",")
        scores=candidate_scores(ranks,master,dividend)
        extra["master"]=dict(as_of=prior,top30=master)
    live=set(symbols[panel["trade"][i-1]&panel["csi300"][i-1]])
    eligible=sorted(set(scores)&live)
    names=sorted(set(eligible)|set(account["shares"]))
    cols=symbols.get_indexer(names)
    if (cols<0).any():
        raise ValueError("Opening portfolio contains an unknown instrument")
    with np.errstate(divide="ignore",invalid="ignore"):
        returns=panel["raw"][i-LOOKBACK:i,cols]/panel["reference"][i-LOOKBACK:i,cols]-1
    return dict(trade_date=trade,signal_date=prior,
                of1=dict(as_of=prior,rankings=ranks),**extra,
                dividend=dict(as_of=current.signal_date,effective_trade_date=current.date,candidates=dividend),
                account=account,market=dict(as_of=prior,eligible=eligible,prices=dict(zip(names,map(float,panel["marks"][i-1,cols]))),
                dates=list(calendar[i-LOOKBACK:i]),
                returns={s:[float(v) if np.isfinite(v) else None for v in series] for s,series in zip(names,returns.T)}))


def daily_inputs(panel, legacy=False):
    from daily_inputs import OUTPUT, START, END
    days=panel["dates"]; symbols=panel["codes"]
    with np.errstate(invalid="ignore",divide="ignore"):
        returns=pd.DataFrame(panel["raw"]/panel["reference"]-1,index=days,columns=symbols)
    of1={}
    for seed in range(42,47):
        frame=pd.read_parquet(ROOT/f"strategies/cross_sectional_of1/results/signals_{seed}.parquet")
        if frame.duplicated(["ticker","date"]).any() or not np.isfinite(frame.score).all():
            raise ValueError("Incomplete OF1 scores")
        frame=frame.sort_values(["date","score","ticker"],ascending=[True,False,True])
        of1[seed]=frame.ticker.str[2:].groupby(frame.date).agg(list).to_dict()
    if legacy:
        master=pd.read_csv(OUTPUT/"master_csi300.csv",dtype=str).set_index("date",verify_integrity=True)
    dividend=pd.read_csv(OUTPUT/"dividend_monthly_csi300.csv",dtype=str,keep_default_na=False).set_index("date",verify_integrity=True)
    latest_dividend=None
    scores_by_day={}
    for i,trade in enumerate(days):
        if not START<=trade<=END:
            continue
        prior=days[i-1]
        if trade[:7]!=prior[:7]:
            record=dividend.loc[trade]
            assert record.signal_date==prior and record.pool=="csi300"
            latest_dividend=[s for group in (record.low,record.value) for s in group.split(",") if s]
        assert latest_dividend is not None
        rankings=[of1[seed][prior] for seed in of1]
        if legacy:
            row=master.loc[prior]
            assert row.pool=="csi300"
            scores=candidate_scores(rankings,row.stocks.split(","),latest_dividend)
        else:
            scores=dual_scores(rankings,latest_dividend)
        active=set(symbols[panel["csi300"][i-1]&panel["trade"][i-1]])
        scores_by_day[prior]={s:v for s,v in scores.items() if s in active}
    return scores_by_day,returns


def backtest():
    from daily_inputs import OUTPUT,START,END
    from replay import load_panel,simulate
    from report import validate,stats,PERIODS
    panel=load_panel(include_csi300=True)
    scores_by_day,returns=daily_inputs(panel,legacy=True)
    calendar=pd.Index(panel["dates"]); codes=pd.Index(panel["codes"])
    dates=calendar[(calendar>=START)&(calendar<=END)]
    RESULTS.mkdir(parents=True,exist_ok=True)
    score_rows=[(d,s,*values) for d,scores in scores_by_day.items() for s,values in scores.items()]
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(score_rows,columns=["signal_date","symbol","of1","master","dividend"]).to_csv(OUT/"candidates.csv",index=False)
    benchmark=pd.read_csv(OUTPUT/"benchmark_csi300.csv",index_col="date")["000300"]
    curves=pd.DataFrame({"benchmark":benchmark/benchmark.iloc[0]})
    audits={}; accounts={};trade_stats={}
    for method in ("equal","risk_equal","markowitz"):
        plans=[];folder=OUT/method

        def policy(index,held,equity):
            prior=calendar[index];trade=calendar[index+1]
            scores=scores_by_day[prior]
            names=sorted(set(scores)|set(held))
            prices=dict(zip(names,panel["marks"][index,codes.get_indexer(names)].astype(float)))
            window=returns.iloc[index-LOOKBACK+1:index+1].loc[:,names]
            plan=make_plan(trade,prior,scores,held,equity,prices,window,method,retain_lots=False)
            plans.append(plan)
            return plan

        simulate("unified","csi300",panel,None,output_dir=folder,portfolio_policy=policy)
        daily,audit=validate("csi300","unified",panel,calendar,codes,dates,account_dir=folder)
        holdings=pd.read_csv(folder/"positions.csv",dtype={"symbol":str}).groupby("date").symbol.agg(set)
        fills=pd.read_csv(folder/"fills.csv",dtype={"symbol":str})
        buys=fills.loc[fills.net_quantity>0].groupby("date").symbol.agg(set)
        (folder/"plans.jsonl").write_text("".join(json.dumps(p,allow_nan=False)+"\n" for p in plans),encoding="utf-8")
        before=set();stats_rows=[]
        for p in plans:
            day=p["trade_date"];prior=p["signal_date"];after=holdings.get(day,set())
            exits=before-after
            assert before==set(p["opening_symbols"]) and len(exits)<=5 and len(after)<=30
            assert buys.get(day,set())<=set(scores_by_day[prior])
            assert set(p["weights"])-set(p["carry_only"])<=set(scores_by_day[prior])
            assert not ((set(p["carry_only"])) & buys.get(day,set()))
            stats_rows.append((day,len(after),len(exits),len(after-before),len(p["weights"]),len(scores_by_day[prior])))
            before=after
        trade_stats[method]=pd.DataFrame(stats_rows,columns=["date","held","exits","entries","target_names","candidates"]).set_index("date")
        trade_stats[method].to_csv(folder/"breadth.csv")
        audits[method]={**audit,"max_names":int(daily.holdings.max()),"max_exits":int(trade_stats[method].exits.max())}
        accounts[method]=daily
        curves[method]=daily.equity.reindex(curves.index)/1e6
        curves.loc[curves.index[0],method]=1.
    if curves.isna().any().any():
        raise ValueError("Missing NAV")
    curves.to_csv(RESULTS/"nav.csv",index_label="date")
    rows=[]
    for method,series in curves.items():
        for period,(lo,hi) in PERIODS.items():
            segment=series.loc[lo:hi]
            row=dict(method=method,period=period,**stats(segment,series.loc[series.index<segment.index[0]].iloc[-1]))
            if method in accounts:
                part=accounts[method].loc[segment.index]
                row.update(fees=part.fees.sum(),exposure=(1-part.cash/part.equity).mean(),
                           turnover=(part.turnover/part.equity).mean(),avg_holdings=part.holdings.mean(),
                           avg_exits=trade_stats[method].loc[segment.index].exits.mean())
            rows.append(row)
    metrics=pd.DataFrame(rows)
    metrics.to_csv(RESULTS/"metrics.csv",index=False)
    (RESULTS/"audit.json").write_text(json.dumps(audits,ensure_ascii=False,indent=2),encoding="utf-8")
    draw(curves)
    print(metrics.to_string(index=False))


def draw(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts={f.name for f in font_manager.fontManager.ttflist}
    for font in ("Microsoft YaHei","SimHei","Noto Sans CJK SC"):
        if font in fonts:
            plt.rcParams["font.family"]=font
            break
    fig,ax=plt.subplots(figsize=(10.2,4.8),layout="constrained")
    for key,label,color in [("markowitz","均值–方差选股与配权","#206278"),("risk_equal","风险选股、等权","#956A9A"),
                            ("equal","按信号排名选股、等权","#C68226"),("benchmark","沪深 300 价格指数","#47515C")]:
        ax.plot(pd.to_datetime(curves.index),curves[key],label=label,color=color,
                lw=1.9 if key=="markowitz" else 1.4,ls="--" if key=="benchmark" else "-")
    ax.set_title("沪深 300 · 三策略候选股的统一 Top30/Drop5 组合",loc="left")
    ax.set_xlim(pd.Timestamp(curves.index[0]),pd.Timestamp(curves.index[-1]))
    ax.set_ylabel("净值（期初 = 1）");ax.grid(axis="y",alpha=.2);ax.legend(frameon=False,ncol=2)
    ax.spines[["right","top"]].set_visible(False)
    fig.savefig(RESULTS/"nav.png",dpi=165);plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    replay_cli=commands.add_parser("backtest")
    replay_cli.add_argument("--prior-execution",action="store_true",help="Sensitivity to the prior whole-lot fallback")
    snap=commands.add_parser("snapshot",help="Read local dated signals and combine them with the supplied closing account")
    snap.add_argument("trade_date")
    snap.add_argument("account",type=Path)
    snap.add_argument("output",type=Path)
    cli=commands.add_parser("plan")
    cli.add_argument("snapshot",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--method",choices=(*DUAL_METHODS,"risk_equal"))
    for command in (snap,cli,replay_cli):
        command.add_argument("--legacy-three",action="store_true",help="Reproduce the archived three-strategy experiment")
    args=parser.parse_args()
    if args.command=="backtest":
        if args.legacy_three:
            if args.prior_execution:
                parser.error("prior-execution applies to the two-strategy study")
            backtest()
        else:
            from dual_study import run
            run(args.prior_execution)
    elif args.command=="snapshot":
        from signals import write_json
        write_json(args.output,archived_snapshot(args.trade_date,json.loads(args.account.read_text(encoding="utf-8-sig")),args.legacy_three))
    else:
        method=args.method or ("markowitz" if args.legacy_three else
                               json.loads((DUAL_RESULTS/"selection.json").read_text(encoding="utf-8"))["method"])
        valid=("equal","risk_equal","markowitz") if args.legacy_three else DUAL_METHODS
        if method not in valid:
            parser.error("method is unavailable for this signal set")
        packet=external_plan(json.loads(args.snapshot.read_text(encoding="utf-8-sig")),method,args.legacy_three)
        from signals import write_json
        write_json(args.output,packet)
