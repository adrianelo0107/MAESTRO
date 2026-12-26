"""Replay full-market FactorGCL forecasts and compare the three continuous CSI 300 accounts."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from industry import Industry, ROOT
from factor_inference import load_year, score_market

GRU=ROOT.parent/"cross_sectional_gru"
sys.path.insert(0,str(GRU))
from annual_backtest import period_metrics
from quarterly_backtest import digest, simulate_and_check
from signal_metrics import daily_correlations, realized_panel
from windows import CFG, Windows
sys.path.insert(0,str(ROOT/"upstream/code"))
from factorgcl.config import ModelConfig
from factorgcl.models import make_model


def load_panel(path,pool):
    with np.load(path,allow_pickle=False) as data:
        return Windows(data,pool)


@torch.inference_mode()
def score_series(execution, days, industry):
    history=load_panel(GRU/"artifacts/panel.npz","all_a")
    minute=load_panel(ROOT/"artifacts/minute_all.npz","all_a")
    dates=execution.dates[days]
    scores=np.full((len(days),len(execution.stocks)),np.nan)
    records=[]
    rankings=[]
    max_parity_error=0.
    training_calendar=history.dates
    for year in (2024,2025,2026):
        source=minute if year==2026 else history
        ids=pd.Index(source.stocks).get_indexer(execution.stocks)
        # Some later constituent tickers have no column in the pre-2026 archive.
        graph_sector=industry.panel(source.dates,source.stocks)
        group=np.flatnonzero(np.char.startswith(dates,str(year)))
        weights=load_year(dates[group[0]])
        folder=ROOT/"models"/str(year)
        meta=json.loads((folder/"complete.json").read_text())
        trace=json.loads((folder/"selection.json").read_text())
        best=max(trace,key=lambda row:row["mean_ic"])
        if (meta["best_epoch"]!=best["epoch"] or meta["best_validation_ic"]!=best["mean_ic"]
                or len(trace)!=min(100,best["epoch"]+20) or digest(folder/"selection.json")!=meta["selection_sha256"]):
            raise ValueError("Incorrect selection for "+str(year))
        for part,lo,hi in (("train",year-6,year-2),("validation",year-1,year-1)):
            sample=training_calendar[(training_calendar>=f"{lo}-01-01")&(training_calendar<=f"{hi}-12-31")]
            assert (meta[part+"_first"],meta[part+"_last"],meta[part+"_last_label"],meta[part+"_days"]) == (
                sample[0],sample[-22],sample[-1],len(sample)-21)
        assert meta["train_last_label"]<meta["validation_first"]<meta["validation_last_label"]<dates[group[0]]
        assert industry.codes==weights["industry_codes"].tolist()
        model=make_model(ModelConfig(input_dim=5,prior_factors=len(industry.codes)),len(CFG["horizons"])).eval()
        model.load_state_dict({name:torch.from_numpy(weights[name]) for name in model.state_dict()})
        sectors_count=len(industry.codes)
        head=CFG["horizons"].index(5)
        for i in group:
            d=source.dates.searchsorted(dates[i])
            assert source.dates[d]==dates[i]
            cols=np.flatnonzero(source.eligible[d])
            labels=graph_sector[d,cols]
            beta=np.zeros((len(cols),sectors_count),np.float32)
            known=np.flatnonzero(labels>=0)
            beta[known,labels[known]]=1
            x=source.inputs(d,cols,weights["scaler"])
            prediction=model.predict(torch.from_numpy(x),torch.from_numpy(beta)).numpy()
            if not np.isfinite(prediction).all():
                raise ValueError("Nonfinite full-market predictions")
            pool=np.flatnonzero(execution.eligible[days[i]])
            if (ids[pool]<0).any(): raise ValueError("Eligible benchmark name absent from market")
            # Apply the identical signal-time inputs mask as strategy 1, including missing minute bars.
            pos=pd.Index(cols).get_indexer(ids[pool])
            if (pos<0).any() or len(pool)<30: raise ValueError("GRU and FactorGCL eligible sets differ")
            scores[i,pool]=prediction[pos,head]
            rankings.append(pd.DataFrame({"date":dates[i],"symbol":execution.stocks[pool],"score_5":scores[i,pool]}))
            records.append(dict(date=dates[i],market_nodes=len(cols),market_known_industry=len(known),
                                eligible_csi300=len(pool),csi300_known_industry=int((labels[pos]>=0).sum())))
            if i in (group[0],group[-1]):
                def blocks():
                    for off in range(0,len(cols),192):
                        sub=cols[off:off+192]
                        yield source.stocks[sub],source.x[d-59:d+1,sub].transpose(1,0,2)
                stocks,portable,portable_sectors=score_market(blocks(),weights,dates[i],industry)
                np.testing.assert_array_equal(stocks,source.stocks[cols])
                np.testing.assert_array_equal(portable_sectors,labels)
                np.testing.assert_allclose(portable,prediction,atol=3e-5,rtol=2e-5)
                max_parity_error=max(max_parity_error,float(abs(portable-prediction).max()))
        print(year,"scored",len(group),"days",flush=True)
    pd.concat(rankings,ignore_index=True).to_parquet(ROOT/"artifacts/test_scores.parquet",index=False)
    return scores,pd.DataFrame(records),max_parity_error


def plot(nav):
    fig,ax=plt.subplots(figsize=(10.4,3.75),layout="constrained")
    dates=pd.to_datetime(nav.date)
    for col,label,color,width in (("csi300","CSI 300 price index","#54725c",1.3),
                                ("gru","Annual GRU (strategy 1)","#a85420",1.45),
                                ("factorgcl","Annual FactorGCL","#145f9c",1.8)):
        ax.plot(dates,nav[col],label=label,color=color,linewidth=width)
    ax.set(xlim=(dates.iloc[0],dates.iloc[-1]),ylabel="Net asset value",title="CSI 300 | Top 30, 5-session holding period")
    ax.grid(axis="y",alpha=.22)
    ax.legend(ncol=3,fontsize=9)
    for ext in ("png","pdf"):
        fig.savefig(ROOT/"results"/("equity."+ext),dpi=240,metadata={"CreationDate":None} if ext=="pdf" else None)
    plt.close(fig)


def main():
    torch.set_num_threads(4)
    out=ROOT/"results"
    out.mkdir(exist_ok=True)
    (ROOT/"artifacts").mkdir(exist_ok=True)
    p=json.loads((GRU/"results/provenance.json").read_text(encoding="utf-8"))
    for name in ("annual_nav.csv","annual_metrics.csv","annual_daily_ic.csv"):
        assert digest(GRU/"results"/name)==p["result_sha256"][name]
    for rel,sha in p["quarterly_refit"]["input_sha256"].items():
        assert digest(GRU/rel)==sha
    sources=json.loads((ROOT/"models/inputs.json").read_text())
    for rel,sha in sources.items():
        source=GRU/"artifacts/panel.npz" if rel=="panel" else ROOT.parent/rel
        assert digest(source)==sha,rel
    execution=load_panel(GRU/"artifacts/quarterly/full.npz","csi300")
    days=np.flatnonzero(execution.dates>="2024-01-01")
    refnav=pd.read_csv(GRU/"results/annual_nav.csv")
    refsignal=pd.read_csv(GRU/"results/annual_daily_ic.csv")
    refmetrics=pd.read_csv(GRU/"results/annual_metrics.csv")
    np.testing.assert_array_equal(execution.dates[days],refnav.date)
    np.testing.assert_array_equal(refsignal.date,refnav.date)
    # The lookback across 2025 year-end must be measured on the same minute tape as the GRU.
    reference_minute=load_panel(GRU/"artifacts/quarterly/minute_scoring.npz","csi300")
    minute_rows=np.flatnonzero(execution.dates>="2026-01-01")
    member_cols=pd.Index(execution.stocks).get_indexer(reference_minute.stocks)
    assert (member_cols>=0).all()
    execution.eligible[minute_rows]=False
    execution.eligible[np.ix_(minute_rows,member_cols)]=reference_minute.eligible[reference_minute.dates>="2026-01-01"]
    scores,coverage,error=score_series(execution,days,Industry())
    raw=realized_panel(execution,days,np.isfinite(scores),5)
    daily=daily_correlations(scores,raw)
    audit=json.loads((GRU/"artifacts/quarterly/panel_audit.json").read_text())
    curve,cohorts,delta=simulate_and_check(execution,scores,days,audit["last_missing_limits"])
    np.testing.assert_array_equal(cohorts.signal,refnav.date.iloc[:-6])
    np.testing.assert_array_equal(cohorts.entry,refnav.date.iloc[1:-5])
    np.testing.assert_array_equal(cohorts.scheduled_exit,refnav.date.iloc[6:])
    np.testing.assert_array_equal(cohorts.sleeve,np.arange(len(cohorts))%5)
    metrics=period_metrics(curve,daily,refmetrics,delta).assign(strategy="factorgcl")
    baseline=refmetrics[refmetrics.strategy.isin(["annual","csi300"])].copy()
    baseline["strategy"]=baseline.strategy.replace("annual","gru")
    metrics=pd.concat([metrics,baseline],ignore_index=True)
    nav=pd.DataFrame(dict(date=refnav.date,factorgcl=curve.nav,gru=refnav.annual,csi300=refnav.csi300,
                          turnover=curve.turnover,fee=curve.fee,blocked_buys=curve.blocked_buys,
                          overdue_value=curve.overdue_value,cash=curve.cash))
    coverage["IC"],coverage["RankIC"]=daily
    coverage["gru_IC"]=refsignal.annual_IC
    coverage["gru_RankIC"]=refsignal.annual_RankIC
    nav.to_csv(out/"nav.csv",index=False)
    coverage.to_csv(out/"daily.csv",index=False)
    metrics.to_csv(out/"metrics.csv",index=False)
    cohorts.to_csv(out/"cohorts.csv",index=False)
    versions=pd.DataFrame([json.loads((ROOT/f"models/{y}/complete.json").read_text()) for y in (2024,2025,2026)])
    versions.to_csv(out/"versions.csv",index=False)
    plot(nav)
    print("Maximum portable/PyTorch score difference",error)
    print(metrics[metrics.period.isin(["full","2024","2025","2026"])].to_string(index=False))
    info=dict(parity_max_abs=error,parity_dates=6,terminal_fill_nav_delta=delta,training_inputs=sources,
              minute_all_sha256=digest(ROOT/"artifacts/minute_all.npz"),gru_result_sha256=p["result_sha256"]["annual_nav.csv"],
              result_sha256={f.name:digest(f) for f in sorted(out.iterdir()) if f.suffix in (".csv",".png",".pdf")})
    info.update(industry_sources=json.loads((ROOT/"sources.json").read_text(encoding="utf-8")),
                seed=CFG["seed"],selected_gru_strategy_id=1,
                strategy_code_sha256={name:digest(ROOT/name) for name in (
                    "backtest.py","cufel_factor.py","factor_inference.py","prepare_minutes.py","industry.py","train_annual.py")})
    for key,name in (("model_backup_sha256","models.tgz"),("annual_training_source_sha256","training_source.tgz")):
        archive=ROOT/"artifacts"/name
        if archive.is_file():
            info[key]=digest(archive)
    course=out/"course_check.json"
    if course.is_file():
        check=json.loads(course.read_text(encoding="utf-8"))
        if check["weights_sha256"]==digest(ROOT/"models"/check["signal_date"][:4]/"weights.npz"):
            info.update(course_sample=check,course_check_sha256=digest(course))
    (out/"provenance.json").write_text(json.dumps(info,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
