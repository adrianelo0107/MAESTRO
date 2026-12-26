"""Score twelve quarterly vintages and a frozen GRU on one continuous CSI 300 ledger."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from inference import predict_windows
from portfolio import performance, simulate
from signal_metrics import daily_correlations, prediction_summary, realized_panel
from windows import CFG, ROOT, Windows


CACHE = ROOT / "artifacts/quarterly"
RESULTS = ROOT / "results"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def model_for_quarter(fits, quarter, expected_hash, first_signal):
    folder = fits / str(quarter)
    info = json.loads((folder / "complete.json").read_text())
    selection = json.loads((folder / "selection.json").read_text())
    history = selection["history"]
    best = max(history, key=lambda row: row["mean_ic"])
    if (info["quarter"] != str(quarter) or info["last_label"] >= first_signal
            or info["val_last_label"] >= first_signal or info["select_last_label"] >= info["val_first"]
            or info["panel_sha256"] != expected_hash or selection["signature"] != info["signature"]
            or info["epochs"] != best["epoch"] or info["best_ic"] != best["mean_ic"]):
        raise ValueError(f"Invalid chronology or model selection for {quarter}")
    weights = folder / "weights.npz"
    if digest(weights) != info["weights_sha256"]:
        raise ValueError(f"Weight checksum mismatch for {quarter}")
    with np.load(weights, allow_pickle=False) as archive:
        return dict(archive), info


def simulate_and_check(data, scores, days, names_missing_limits):
    args = (CFG["top_k"], CFG["one_way_fee"])
    curve, cohorts = simulate(data.dates, data.stocks, data.bars, scores, 5, days[0], days[-1], *args)
    if names_missing_limits:
        alternative = data.bars.copy()
        alternative[days[-1],np.isin(data.stocks,names_missing_limits),5:] = np.nan
        upper, _ = simulate(data.dates,data.stocks,alternative,scores,5,days[0],days[-1],*args)
        # End-of-tape liquidity uncertainty is separate from the conservative headline account.
        last_bound = float(upper.nav.iloc[-1]-curve.nav.iloc[-1])
    else:
        last_bound = 0.
    return curve, cohorts, last_bound


def main(fits):
    selected = json.loads((ROOT / "selected_strategy.json").read_text())
    if (selected["training_pool"], selected["trading_pool"], selected["holding_sessions"]) != ("all_a","csi300",5):
        raise ValueError("This comparison is for the published 5-day CSI 300 strategy")
    full = CACHE / "full.npz"
    with np.load(full, allow_pickle=False) as archive:
        data = Windows(archive, "csi300")
    with np.load(CACHE / "minute_scoring.npz", allow_pickle=False) as archive:
        minute = Windows(archive,"csi300")
    minute_cols = pd.Index(data.stocks).get_indexer(minute.stocks)
    if (minute_cols < 0).any():
        raise ValueError("Minute candidate missing from continuous execution ledger")
    days = np.flatnonzero(data.dates >= "2024-01-01")
    dates = data.dates[days]
    quarters = pd.DatetimeIndex(dates).to_period("Q")
    old_hash = json.loads((ROOT / "artifacts/panel.json").read_text())["panel_sha256"]
    full_hash = digest(full)
    frozen_path = ROOT / "models/all_a.npz"
    expected = json.loads((RESULTS / "provenance.json").read_text(encoding="utf-8"))["models"]["all_a"]["inference_sha256"]
    if digest(frozen_path) != expected:
        raise ValueError("Incorrect frozen reference")
    with np.load(frozen_path) as archive:
        frozen = dict(archive)
    matrices = {name: np.full((len(days),len(data.stocks)),np.nan) for name in ("quarterly","frozen")}
    versions = []
    for quarter in quarters.unique():
        ids = np.flatnonzero(quarters == quarter)
        model, meta = model_for_quarter(fits, quarter, old_hash if str(quarter) <= "2026Q1" else full_hash, dates[ids[0]])
        versions.append(dict(**meta, first_signal=dates[ids[0]], last_signal=dates[ids[-1]]))
        for i in ids:
            day = days[i]
            source = minute if dates[i] >= "2026-01-01" else data
            anchor = source.dates.searchsorted(dates[i])
            if source.dates[anchor] != dates[i]:
                raise ValueError("Daily signal calendar mismatch")
            available = np.flatnonzero(source.eligible[anchor])
            stocks = minute_cols[available] if source is minute else available
            x = source.x[anchor-CFG["lookback"]+1:anchor+1,available].transpose(1,0,2)
            for name, params in (("quarterly",model),("frozen",frozen)):
                keep, pred = predict_windows(x,params)
                if not keep.all() or not np.isfinite(pred).all() or len(stocks)<CFG["top_k"]:
                    raise ValueError(f"Incomplete scores on {dates[i]}")
                matrices[name][i,stocks] = pred[:,params["horizons"].tolist().index(5)]
    if len(versions)!=12:
        raise ValueError("Missing quarter")
    raw = realized_panel(data,days,np.isfinite(matrices["quarterly"]),5)
    audit = json.loads((CACHE/"panel_audit.json").read_text())
    bench = pd.concat([pd.read_csv(p,index_col="date").close for p in
        (RESULTS/"csi300_close.csv",RESULTS/"csi300_close_2026.csv")],verify_integrity=True)
    if list(bench.index)!=list(dates) or not np.isfinite(bench).all():
        raise ValueError("Benchmark and curve trading dates differ")
    nav = pd.DataFrame({"date":dates,"quarter":quarters.astype(str),"csi300":bench.to_numpy()/bench.iloc[0]})
    daily_signal = nav[["date", "quarter"]].copy()
    rows = []
    for name in ("quarterly","frozen","csi300"):
        if name != "csi300":
            curve, cohorts, terminal_difference = simulate_and_check(data,matrices[name],days,audit["last_missing_limits"])
            nav[name] = curve.nav
            nav[name+"_turnover"] = curve.turnover
            nav[name+"_fee"] = curve.fee
            nav[name+"_blocked_buys"] = curve.blocked_buys
            cohorts["signal_quarter"] = pd.to_datetime(cohorts.signal).dt.to_period("Q").astype(str)
            destination = RESULTS / "quarterly_cohorts.csv" if name == "quarterly" else CACHE / "frozen_cohorts.csv"
            cohorts.to_csv(destination,index=False)
            if len(cohorts)!=len(days)-6 or not (cohorts.sleeve.to_numpy()==np.arange(len(cohorts))%5).all():
                raise ValueError("Rolling schedule interrupted")
            daily_ic, daily_rank_ic = daily_correlations(matrices[name], raw)
            daily_signal[name+"_IC"] = daily_ic
            daily_signal[name+"_RankIC"] = daily_rank_ic
        else:
            curve = pd.DataFrame({"nav":nav.csi300})
            terminal_difference = np.nan
        for label in ["full","2024","2025","2026",*quarters.unique().astype(str)]:
            if label == "full":
                idx = np.arange(len(days))
            elif "Q" in label:
                idx = np.flatnonzero(quarters == pd.Period(label,freq="Q"))
            else:
                idx = np.flatnonzero(np.char.startswith(dates,label))
            first, last = idx[0], idx[-1]
            # Include the return from the preceding session for ongoing annual accounts.
            values = curve.nav.iloc[max(0,first-1):last+1].to_numpy()
            ret = values[1:]/values[:-1]-1
            cr = values[-1]/values[0]-1
            metrics = dict(AR=(1+cr)**(CFG["annual_days"]/len(ret))-1,CR=cr,
                           SR=ret.mean()/ret.std(ddof=1)*np.sqrt(CFG["annual_days"]),
                           MDD=(1-values/np.maximum.accumulate(values)).max())
            if name!="csi300":
                metrics.update(prediction_summary(daily_ic.iloc[idx], daily_rank_ic.iloc[idx]))
                metrics["turnover"] = curve.turnover.iloc[max(1,first):last+1].mean()
                metrics["blocked_buys"] = curve.blocked_buys.iloc[first:last+1].sum()
                if label=="full":
                    independent = performance(curve,CFG["annual_days"])
                    np.testing.assert_allclose([metrics[k] for k in ("AR","CR","SR","MDD")],
                                               [independent[k] for k in ("AR","CR","SR","MDD")])
            rows.append(dict(period=label,strategy=name,start=dates[first],end=dates[last],sessions=len(idx),
                             terminal_fill_nav_delta=terminal_difference if last==len(days)-1 else np.nan,**metrics))
    for col in ("quarterly","frozen","csi300"):
        subset = [r for r in rows if r["strategy"] == col]
        for periods in (["2024","2025","2026"],quarters.unique().astype(str)):
            compounded = np.prod([1+r["CR"] for r in subset if r["period"] in periods])
            np.testing.assert_allclose(compounded,nav[col].iloc[-1],atol=1e-12)
    summary = pd.DataFrame(rows)
    summary.to_csv(RESULTS/"quarterly_metrics.csv",index=False)
    nav.to_csv(RESULTS/"quarterly_nav.csv",index=False)
    daily_signal.to_csv(RESULTS/"quarterly_daily_ic.csv",index=False)
    pd.DataFrame(versions).to_csv(RESULTS/"quarterly_versions.csv",index=False)
    fig, ax = plt.subplots(figsize=(10,3.2))
    for key, label in [("quarterly","Quarterly refit"),("frozen","Frozen GRU"),("csi300","CSI 300 price index")]:
        ax.plot(pd.to_datetime(nav.date),nav[key],label=label,linewidth=1.3)
    ax.set(title="CSI 300 | GRU Top 30, 5-session cohorts",ylabel="Net asset value")
    ax.grid(alpha=.2)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(RESULTS/"quarterly_nav.png",dpi=300)
    fig.savefig(RESULTS/"quarterly_nav.pdf",metadata={"CreationDate":None})
    plt.close(fig)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fits",type=Path,default=ROOT/"models/quarterly")
    main(parser.parse_args().fits)
