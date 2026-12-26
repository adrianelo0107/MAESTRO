"""Run the original Qlib TopkDropoutStrategy with CUFEL directional limits and fees."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from experiment import CFG, END, EXECUTION, PROVIDER, ROOT, YEARS, digest, save_json


def correlations(values, returns):
    ok = np.isfinite(values) & np.isfinite(returns)
    x, y = values[ok], returns[ok]
    if len(x)<2 or np.ptp(x)==0 or np.ptp(y)==0:
        raise ValueError("No defined cross-sectional correlation")
    return len(x), float(np.corrcoef(x,y)[0,1]), float(np.corrcoef(rankdata(x),rankdata(y))[0,1])


def read_seed(runs, metadata, seed, years=YEARS, pool="csi300"):
    calendar, tickers, eligible, membership, label, trade = metadata
    frames, daily = [], []
    editions = []
    for year in years:
        folder = runs/str(year)/str(seed)
        split = json.loads((folder.parent/"split.json").read_text())
        result = json.loads((folder/"scores.json").read_text())
        history = pd.read_csv(folder/"history.csv")
        best = history.loc[history.valid_rank_ic.idxmax()]
        if (result["best_epoch"]!=best.epoch or not np.isclose(result["valid_rank_ic"],best.valid_rank_ic,atol=1e-14,rtol=0)
                or result["epochs"]!=len(history) or split["smoke"] or result["seed"]!=seed):
            raise ValueError(f"Validation result mismatch for {year}/{seed}")
        with np.load(folder/"predictions.npz",allow_pickle=False) as f:
            days, scores, risk = f["days"], f["mean"], f["risk"]
            np.testing.assert_array_equal(tickers,f["tickers"])
            np.testing.assert_array_equal(calendar[days],f["calendar"])
        test_start,test_end = map(np.datetime64,split["splits"]["test"])
        test_days = np.flatnonzero((calendar>=test_start) & (calendar<=test_end))
        expected_days = (np.r_[test_days[0]-1,test_days] if year==years[0] else test_days)
        np.testing.assert_array_equal(days,expected_days)
        selected = eligible[:,days].T
        np.testing.assert_array_equal(np.isfinite(scores),selected)
        np.testing.assert_array_equal(np.isfinite(risk),selected)
        assert (risk[selected]>0).all()
        report = pd.read_csv(folder/"test_daily.csv")
        evaluator = test_days[:-2]
        np.testing.assert_array_equal(calendar[evaluator].astype(str),report.date)
        verification = []
        for day in evaluator:
            score = scores[day-days[0]]
            y = label[:,day]
            ok = trade[:,day+1] & trade[:,day+2]
            np.testing.assert_array_equal(ok,np.isfinite(y))
            all_a = correlations(score,y)
            members = membership[:,day]
            component = correlations(score[members],y[members])
            verification.append((all_a[0],all_a[2]))
            daily.append((str(calendar[day]),year,*all_a,*component))
        np.testing.assert_allclose(verification,report[["stocks","RankIC"]],atol=1e-11,rtol=0)
        row,col = np.where(selected if pool=="all_a" else (membership[:,days].T & selected))
        idx = pd.MultiIndex.from_arrays([pd.to_datetime(calendar[days[row]]),tickers[col]],names=["datetime","instrument"])
        frames.append(pd.Series(scores[row,col],index=idx,name="score"))
        files = {name:digest(folder/name) for name in ("best.pt","predictions.npz","history.csv","scores.json")}
        editions.append(dict(year=year,seed=seed, **{key:result[key] for key in
            ("best_epoch","epochs","valid_rank_ic","identity","test_days","test_rows")}, training=split["days"]["train"],
            validation=split["days"]["valid"],test=split["days"]["test"],sha256=files))
    signal = pd.concat(frames,verify_integrity=True).sort_index()
    pred = pd.DataFrame(daily,columns=["date","year","all_a_stocks","all_a_IC","all_a_RankIC",
                                       "csi300_stocks","csi300_IC","csi300_RankIC"])
    return signal,pred,editions


def run(panel, audit, provider, output, whole_lots=False, *, score_panel=ROOT/"artifacts/panel",
        runs=ROOT/"artifacts/runs", start="2024-01-01", years=YEARS, pool="csi300", execution_flags=None):
    import qlib
    from execution import block_flags, course_execution
    from qlib.constant import REG_CN
    from qlib.contrib.evaluate import backtest_daily
    from qlib.contrib.strategy import TopkDropoutStrategy

    qlib.init(provider_uri=str(provider.resolve()), region=REG_CN, kernels=2,
              expression_cache=None, dataset_cache=None)
    metadata = [np.load(score_panel/(f+".npy"),mmap_mode="r") for f in ("calendar","tickers","eligible","csi300","label","trade")]
    calendar,tickers,eligible,membership,_,_ = metadata
    dates = calendar[(calendar >= np.datetime64(start)) & (calendar <= np.datetime64(END))]
    first_signal = np.searchsorted(calendar,dates[0])-1
    if pool=="all_a" and execution_flags is None:
        raise ValueError("Full-market execution requires the supplemental price-limit data")
    candidate_mask = eligible if pool=="all_a" else membership
    candidates = tickers[candidate_mask[:,first_signal:].any(1)].tolist()
    if execution_flags is not None:
        coverage = json.loads(audit.read_text())
        if digest(execution_flags)!=coverage["flags_sha256"] or digest(panel)!=coverage["base_panel_sha256"]:
            raise ValueError("Execution manifest differs from the source panels")
        with np.load(execution_flags,allow_pickle=False) as tape:
            np.testing.assert_array_equal(tape["dates"],dates.astype(str))
            col = pd.Index(tape["stocks"]).get_indexer([stock[2:] for stock in candidates])
            if (col<0).any():
                raise ValueError("Eligible securities are absent from the execution tape")
            pairs = pd.MultiIndex.from_product([pd.to_datetime(dates),candidates],names=["datetime","instrument"])
            flags = pd.DataFrame({key:tape[key][:,col].ravel() for key in ("limit_buy","limit_sell","uncertain")},
                                 index=pairs).reorder_levels(["instrument","datetime"]).sort_index()
    else:
        flags = block_flags(panel,dates,candidates,json.loads(audit.read_text())["last_missing_limits"])
    uncertain_dates = flags.index.get_level_values("datetime")[flags.uncertain]
    execution = {key:EXECUTION[key] for key in ("open_cost","close_cost","min_cost")}
    trade_unit = EXECUTION["trade_unit"] if whole_lots else None

    CourseExchange, WholeLotDropout = course_execution(flags, dates, candidates, execution, trade_unit)
    market, optimistic = CourseExchange(), CourseExchange(allow_uncertain=True)
    cfg = CFG["backtest"]
    output.mkdir(parents=True,exist_ok=True)
    versions, bound_checks, end_exposure = [], {}, {}
    for seed in CFG["seeds"]:
        signal,pred,editions = read_seed(runs,metadata,seed,years,pool)
        signal = signal.loc[signal.index.get_level_values("datetime")>=pd.Timestamp(calendar[first_signal])]
        pred = pred.loc[pred.date>=str(dates[0])]
        np.testing.assert_array_equal(signal.index.get_level_values("datetime").unique(),pd.to_datetime(calendar[first_signal:]))

        def replay(exchange):
            strategy_type = WholeLotDropout if whole_lots else TopkDropoutStrategy
            strategy = strategy_type(signal=signal,topk=cfg["topk"],n_drop=cfg["n_drop"],
                                     hold_thresh=1,risk_degree=.95,forbid_all_trade_at_limit=False)
            report, positions = backtest_daily(start_time=str(dates[0]),end_time=str(dates[-1]),strategy=strategy,
                                               account=EXECUTION["account"],benchmark="SH000300",
                                               exchange_kwargs={"exchange":exchange})
            np.testing.assert_array_equal(report.index.to_numpy(dtype="datetime64[D]"),dates)
            report["net"] = report["return"] - report.cost
            report["nav"] = report.account/EXECUTION["account"]
            report["holdings"] = [len(positions[day].get_stock_list()) for day in report.index]
            np.testing.assert_allclose(report.nav,(1+report.net).cumprod(),atol=2e-11,rtol=0)
            if (report.cash < -1e-7).any() or report.holdings.iloc[0]<=0:
                raise ValueError("Incorrect opening cash or positions")
            if not (report.cost.between(report.turnover*execution["open_cost"]-1e-10,
                                        report.turnover*execution["close_cost"]+1e-10)).all():
                raise ValueError("Costs exceed the allowed directional fees")
            return report,positions[report.index[-1]]

        report, ending = replay(market)
        alternative, _ = replay(optimistic)
        if len(uncertain_dates):
            before_uncertainty = report.index<uncertain_dates.min()
            np.testing.assert_array_equal(report.nav[before_uncertainty],alternative.nav[before_uncertainty])
        else:
            np.testing.assert_array_equal(report.nav,alternative.nav)
        bound_checks[str(seed)] = float(alternative.nav.iloc[-1]-report.nav.iloc[-1])
        if pool=="all_a":
            quotes = market.quote_df
            held = ending.get_stock_list()
            closes = quotes.loc[quotes.index.get_level_values("instrument").isin(held),"$close"].dropna()
            latest = closes.reset_index().groupby("instrument").datetime.max()
            no_quote = [stock for stock in held if stock not in latest.index or latest[stock]<report.index[-20]]
            value = sum(ending.get_stock_amount(stock)*ending.get_stock_price(stock) for stock in no_quote)
            end_exposure[str(seed)] = dict(stale_stocks=no_quote,weight=float(value/report.account.iloc[-1]))
        report.to_csv(output/f"nav_{seed}.csv",index_label="date")
        pred.to_csv(output/f"prediction_{seed}.csv",index=False)
        versions.extend(editions)
        print("Completed backtest",seed,float(report.nav.iloc[-1]),flush=True)
    save_json(output/"versions.json",versions)
    save_json(output/"execution.json",dict(account=EXECUTION["account"], **execution, trade_unit=trade_unit,
              engine="Qlib TopkDropoutStrategy",qlib=qlib.__version__,topk=cfg["topk"],n_drop=cfg["n_drop"],risk_degree=.95,
              cutoff=END, terminal_alt_nav_delta=bound_checks,price_limits_panel_sha256=digest(panel),
              price_limits_audit_sha256=digest(audit),
              **(dict(pool=pool,covered_codes=len(candidates),end_stale_exposure=end_exposure,
                      execution_flags_sha256=digest(execution_flags)) if execution_flags is not None else {})))
    save_json(output/"panel_manifest.json",json.loads((score_panel/"manifest.json").read_text()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--panel",type=Path,required=True,help="CUFEL full execution panel")
    cli.add_argument("--audit",type=Path,required=True,help="CUFEL panel audit with uncertain final-limit symbols")
    cli.add_argument("--provider",type=Path,default=PROVIDER)
    cli.add_argument("--output",type=Path,default=ROOT/"results/seed_runs")
    cli.add_argument("--whole-lots",action="store_true")
    cli.add_argument("--score-panel",type=Path,default=ROOT/"artifacts/panel")
    cli.add_argument("--runs",type=Path,default=ROOT/"artifacts/runs")
    cli.add_argument("--start",default="2024-01-01")
    cli.add_argument("--years",type=int,nargs="+",default=YEARS)
    cli.add_argument("--pool",choices=("csi300","all_a"),default="csi300")
    cli.add_argument("--execution-flags",type=Path)
    opts = cli.parse_args()
    run(opts.panel,opts.audit,opts.provider,opts.output,opts.whole_lots,
        score_panel=opts.score_panel,runs=opts.runs,start=opts.start,years=opts.years,
        pool=opts.pool,execution_flags=opts.execution_flags)
