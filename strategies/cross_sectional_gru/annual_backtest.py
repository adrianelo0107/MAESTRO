"""Replay annually selected checkpoints alongside the published continuous accounts."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from inference import predict_windows
from portfolio import performance
from quarterly_backtest import CACHE, RESULTS, digest, simulate_and_check
from signal_metrics import daily_correlations, prediction_summary, realized_panel
from windows import CFG, ROOT, Windows


def annual_model(year, dates, expected_panel):
    folder = ROOT / "models/annual" / str(year)
    info = json.loads((folder / "complete.json").read_text())
    for filename, key in [("weights.npz", "weights_sha256"), ("selection.json", "selection_sha256")]:
        if digest(folder / filename) != info[key]:
            raise ValueError(f"Invalid {year} {filename}")
    history = json.loads((folder / "selection.json").read_text())
    best = max(history, key=lambda r: r["mean_ic"])
    if (info["year"] != year or info["smoke"] or info["pool"] != "all_a"
            or info["panel_sha256"] != expected_panel or info["seed"] != CFG["seed"]
            or info["best_epoch"] != best["epoch"] or info["best_validation_ic"] != best["mean_ic"]
            or info["epochs"] != len(history)):
        raise ValueError(f"Incorrect checkpoint or validation record for {year}")
    for part, first, last in [("train", year-6, year-2), ("validation", year-1, year-1)]:
        selected = dates[(dates >= f"{first}-01-01") & (dates <= f"{last}-12-31")]
        signals = selected[:-(1 + max(CFG["horizons"]))]
        actual = (info[part+"_first"], info[part+"_last"], info[part+"_last_label"], info[part+"_days"])
        if actual != (signals[0], signals[-1], selected[-1], len(signals)):
            raise ValueError(f"Incorrect {part} calendar for {year}")
    test_days = dates[np.char.startswith(dates, str(year))]
    if ((info["first_signal"], info["last_signal"]) != (test_days[0], test_days[-1])
            or not info["train_last_label"] < info["validation_first"] < info["validation_last_label"] < test_days[0]):
        raise ValueError(f"Incorrect evaluation dates for {year}")
    with np.load(folder / "weights.npz", allow_pickle=False) as archive:
        return dict(archive), info


def score_years(data, minute, days, panel_hashes):
    dates = data.dates[days]
    scores = np.full((len(dates), len(data.stocks)), np.nan)
    versions = []
    for year in [2024, 2025, 2026]:
        model, info = annual_model(year, data.dates, panel_hashes[year])
        versions.append(info)
        source = minute if year == 2026 else data
        columns = pd.Index(data.stocks).get_indexer(source.stocks)
        if min(columns) < 0:
            raise ValueError("Stock missing from execution calendar")
        horizon = model["horizons"].tolist().index(5)
        for i in np.flatnonzero(np.char.startswith(dates, str(year))):
            anchor = source.dates.searchsorted(dates[i])
            if source.dates[anchor] != dates[i]:
                raise ValueError(f"Missing input on {dates[i]}")
            stocks = np.flatnonzero(source.eligible[anchor])
            x = source.x[anchor-CFG["lookback"]+1:anchor+1, stocks].transpose(1, 0, 2)
            keep, pred = predict_windows(x, model)
            if not keep.all() or len(stocks) < CFG["top_k"] or not np.isfinite(pred).all():
                raise ValueError(f"Incomplete predictions on {dates[i]}")
            scores[i,columns[stocks]] = pred[:,horizon]
    return scores, pd.DataFrame(versions)


def period_metrics(curve, correlations, references, terminal_delta):
    rows = []
    for ref in references[references.strategy.eq("frozen")].itertuples(index=False):
        selected = curve.date.between(ref.start, ref.end)
        positions = np.flatnonzero(selected)
        if len(positions) != ref.sessions:
            raise ValueError(f"Unmatched portfolio dates in {ref.period}")
        start, end = positions[0], positions[-1]
        nav = curve.nav.iloc[max(start-1,0):end+1]
        ret = nav.pct_change().dropna()
        cr = nav.iloc[-1]/nav.iloc[0] - 1
        metrics = dict(AR=np.expm1(np.log1p(cr)*CFG["annual_days"]/len(ret)),
                       CR=cr, SR=ret.mean()/ret.std()*np.sqrt(CFG["annual_days"]),
                       MDD=(1-nav/nav.cummax()).max())
        if ref.period == "full":
            check = performance(curve, CFG["annual_days"])
            np.testing.assert_allclose(list(metrics.values()), [check[k] for k in metrics])
        rows.append(dict(period=ref.period, strategy="annual", start=ref.start, end=ref.end,
                         sessions=len(positions), terminal_fill_nav_delta=terminal_delta if end==len(curve)-1 else np.nan,
                         **metrics, **prediction_summary(*(s[selected] for s in correlations)),
                         turnover=curve.turnover.iloc[max(1,start):end+1].mean(),
                         blocked_buys=curve.blocked_buys.iloc[start:end+1].sum()))
    result = pd.DataFrame(rows)
    for parts in [result.period.str.fullmatch(r"\d{4}"), result.period.str.contains("Q")]:
        np.testing.assert_allclose((1+result.loc[parts, "CR"]).prod(), curve.nav.iloc[-1], atol=1e-12)
    return result


def plot_curves(nav):
    fig, ax = plt.subplots(figsize=(10.4, 3.7), layout="constrained")
    ticks = pd.to_datetime(nav.date)
    for key, label, color, style, width in [
        ("quarterly","Quarterly GRU", "#86828d", "-", 1.1),
        ("csi300","CSI 300 price index", "#397a52", "-", 1.35),
        ("annual","Annual GRU", "#155ca2", "-", 1.8),
        ("frozen","Frozen GRU", "#b55c0b", "--", 1.35),
    ]:
        ax.plot(ticks,nav[key],color=color,linestyle=style,linewidth=width,label=label)
    ax.set(xlim=(ticks.iloc[0], ticks.iloc[-1]), ylabel="Net asset value",
           title="CSI 300 | GRU Top 30, 5-session holding period")
    ax.grid(axis="y",alpha=.22)
    ax.legend(ncol=4,fontsize=8.5)
    fig.savefig(RESULTS/"annual_nav.png", dpi=240)
    fig.savefig(RESULTS/"annual_nav.pdf", metadata={"CreationDate":None})
    plt.close(fig)


def main():
    provenance = json.loads((RESULTS/"provenance.json").read_text(encoding="utf-8"))
    previous = provenance["quarterly_refit"]
    inputs = previous["input_sha256"]
    for relative, expected in inputs.items():
        if digest(ROOT/relative) != expected:
            raise ValueError(f"Input checksum mismatch: {relative}")
    for name in ("quarterly_nav.csv", "quarterly_metrics.csv", "quarterly_daily_ic.csv"):
        if digest(RESULTS/name) != provenance["result_sha256"][name]:
            raise ValueError(f"Reference checksum mismatch: {name}")
    with np.load(CACHE/"full.npz",allow_pickle=False) as archive:
        data = Windows(archive, "csi300")
    with np.load(CACHE/"minute_scoring.npz",allow_pickle=False) as archive:
        minute = Windows(archive, "csi300")
    history_hash = inputs["artifacts/panel.npz"]
    days = np.flatnonzero(data.dates >= "2024-01-01")
    scores, versions = score_years(data, minute, days, {2024:history_hash, 2025:history_hash,
                                    2026:inputs["artifacts/quarterly/full.npz"]})
    nav = pd.read_csv(RESULTS/"quarterly_nav.csv")
    daily = pd.read_csv(RESULTS/"quarterly_daily_ic.csv")
    refs = pd.read_csv(RESULTS/"quarterly_metrics.csv")
    np.testing.assert_array_equal(data.dates[days], nav.date)
    np.testing.assert_array_equal(nav.date, daily.date)
    if len(nav)!=previous["sessions"] or len(refs)!=48:
        raise ValueError("Incomplete reference accounts")
    audit = json.loads((CACHE/"panel_audit.json").read_text())
    curve, cohorts, terminal_delta = simulate_and_check(data, scores, days, audit["last_missing_limits"])
    np.testing.assert_array_equal(cohorts.signal, nav.date.iloc[:-6])
    np.testing.assert_array_equal(cohorts.entry, nav.date.iloc[1:-5])
    np.testing.assert_array_equal(cohorts.scheduled_exit, nav.date.iloc[6:])
    np.testing.assert_array_equal(cohorts.sleeve, np.arange(len(cohorts)) % 5)
    if not all(len(set(codes.split(","))) == CFG["top_k"] for codes in cohorts.stocks):
        raise ValueError("Incomplete Top 30")
    cohorts["signal_year"] = cohorts.signal.str[:4]
    raw = realized_panel(data, days, np.isfinite(scores), 5)
    correlations = daily_correlations(scores, raw)
    daily["annual_IC"], daily["annual_RankIC"] = correlations
    for field in ("nav", "turnover", "fee", "blocked_buys"):
        nav["annual" if field=="nav" else "annual_"+field] = curve[field]
    annual = period_metrics(curve, correlations, refs, terminal_delta)
    equal_first_model = versions.weights_sha256.iloc[0] == previous["frozen_weights_sha256"]
    if equal_first_model:
        first = nav.date.str.startswith("2024")
        for name in ("","_turnover","_fee","_blocked_buys"):
            np.testing.assert_allclose(nav.loc[first,"annual"+name], nav.loc[first,"frozen"+name], atol=1e-12, rtol=0)
        for name in ("IC","RankIC"):
            np.testing.assert_allclose(daily.loc[first,"annual_"+name], daily.loc[first,"frozen_"+name], atol=1e-12, rtol=0)
    summary = pd.concat([annual, refs], ignore_index=True)
    summary.to_csv(RESULTS/"annual_metrics.csv", index=False)
    nav.to_csv(RESULTS/"annual_nav.csv", index=False)
    daily.to_csv(RESULTS/"annual_daily_ic.csv", index=False)
    cohorts.to_csv(RESULTS/"annual_cohorts.csv", index=False)
    versions.to_csv(RESULTS/"annual_versions.csv", index=False)
    plot_curves(nav)
    print("2024 weights match frozen SHA-256:", equal_first_model)
    print(annual[~annual.period.str.contains("Q")].to_string(index=False))


if __name__ == "__main__":
    main()
