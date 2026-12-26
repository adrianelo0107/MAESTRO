"""Reconcile the historical CSI 300 OF1 account with the cross-universe experiment."""
import numpy as np
import pandas as pd

from daily_inputs import OUTPUT, ROOT, START, END, of1
from replay import load_panel, simulate
from report import DEST, PERIODS, stats, validate


def main():
    inputs = ROOT / "strategies/cross_sectional_of1/results"
    results = DEST / "three_pools"
    results.mkdir(parents=True, exist_ok=True)
    comparison = OUTPUT / "of1_comparison"
    panel = load_panel(include_csi300=True)
    calendar = pd.Index(panel["dates"])
    stocks = pd.Index(panel["stocks"])
    days = calendar[(calendar >= START) & (calendar <= END)]
    prior = calendar[calendar.get_indexer(days) - 1]
    project_scores = {}
    seeds = range(42, 47)
    for seed in seeds:
        frame = pd.read_parquet(inputs / f"signals_{seed}.parquet")
        assert not frame.duplicated(["date","ticker"]).any() and np.isfinite(frame.score).all()
        assert set(frame.date) == set(prior)
        frame = frame.sort_values(["date","score","ticker"], ascending=[True,False,True])
        for day, group in frame.groupby("date", sort=False):
            ids = stocks.get_indexer(group.ticker)
            assert (ids >= 0).all() and panel["csi300"][calendar.get_loc(day),ids].all()
            project_scores[f"{day}_{seed}"] = ids

    historical = pd.read_csv(inputs / "nav.csv",index_col="date").of1
    seed_curves = [pd.read_csv(inputs / f"nav_{seed}.csv",index_col="date").nav for seed in seeds]
    np.testing.assert_allclose(pd.concat(seed_curves,axis=1).mean(axis=1), historical, atol=1e-12,rtol=0)
    assert list(historical.index) == list(days)
    nav = pd.DataFrame({"original":historical})
    original_stats = pd.read_csv(inputs / "financial.csv").query("model == 'of1'").set_index("period")
    for col, value in stats(historical,1.).items():
        if col != "days":
            np.testing.assert_allclose(value,original_stats.loc["全期",col],atol=1e-10,rtol=0)

    native_archive = OUTPUT / "of1_csi_head_ranks.npz"
    if not native_archive.is_file():
        of1("of_shared_csi",native_archive)
    with np.load(OUTPUT / "of1_ranks.npz") as all_scores, np.load(native_archive) as csi_scores:
        common_keys = set(all_scores.files)
        assert set(csi_scores.files) == common_keys and len(common_keys) == 689*len(seeds)
        assert common_keys.issubset(project_scores)
        for name, rankings in (
            ("single_project_full",project_scores),
            ("single_project_common",{key:project_scores[key] for key in common_keys}),
            ("single_archive_csi",csi_scores),
        ):
            folder = comparison / name
            simulate("of1","csi300",panel,rankings,output_dir=folder)
            daily, _ = validate("csi300","of1",panel,calendar,pd.Index(panel["codes"]),days,account_dir=folder)
            assert daily.missing_signal.sum() == (0 if name == "single_project_full" else 3)
            nav[name] = daily.equity/1e6

    joint, _ = validate("csi300","of1",panel,calendar,pd.Index(panel["codes"]),days)
    nav["single_archive_all"] = joint.equity/1e6
    assert nav.notna().all().all()
    rows=[]
    for name in nav:
        for period, (first,last) in PERIODS.items():
            history = nav[name].loc[nav.index<first]
            subset = nav[name].loc[first:last]
            rows.append(dict(case=name,period=period,**stats(subset,history.iloc[-1] if len(history) else 1.)))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(results / "of1_comparison_metrics.csv",index=False)
    nav.to_csv(results / "of1_comparison_nav.csv",index_label="date")
    print(metrics.query("period == '全期'").round(6).to_string(index=False))


if __name__=="__main__":
    main()
