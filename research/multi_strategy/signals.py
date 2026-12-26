"""Build a dated CUFEL planning message from the existing strategy score archives."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "submission"))
from allocation import MASTER_TOP_K, OF1, TEAM_BUDGETS, read_performance, validate_signals, validate_dividend

GRU = ROOT / "strategies/cross_sectional_gru"
OF1_RESULTS = ROOT / "strategies/cross_sectional_of1/results"
MASTER_SIGNALS = ROOT / "strategies/cross_sectional_master/results/signals_master.parquet"


def calendar():
    return (GRU / "universes/day.txt").read_text().splitlines()


def master_candidates(path, prior):
    fields = ["date", "ticker", "score"]
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        rows = pd.read_parquet(path, columns=fields, filters=[("date", "=", prior)])
    elif path.suffix.lower() == ".csv":
        rows = pd.read_csv(path, usecols=fields, dtype={"date":str, "ticker":str}, float_precision="round_trip")
        rows = rows.loc[rows.date == prior]
    else:
        raise ValueError("expected a MASTER ensemble CSV or Parquet")
    codes = rows.ticker.str[2:]
    if (not MASTER_TOP_K <= len(rows) <= 300 or not rows.date.eq(prior).all()
            or not rows.ticker.str.fullmatch(r"(?:SH|SZ)[0-9]{6}",na=False).all()
            or codes.duplicated().any() or not rows.score.between(0,1).all() or rows.score.isna().any()):
        raise ValueError(f"missing or invalid MASTER ensemble scores for {prior}")
    top = rows.sort_values(["score","ticker"], ascending=[False,True]).head(MASTER_TOP_K)
    return top.ticker.str[2:].tolist()


def add_strategy_options(parser):
    profiles = parser.add_mutually_exclusive_group()
    profiles.add_argument("--team", action="store_true", help="Use OF1, dividend and MASTER")
    profiles.add_argument("--master-only", action="store_true", help="Use MASTER alone")
    parser.add_argument("--dividend-dir", type=Path)
    parser.add_argument("--without-gru", action="store_true")
    parser.add_argument("--master-signals", type=Path, help="Dated MASTER ensemble scores (CSV or Parquet)")


def strategy_options(args):
    if args.master_only:
        if args.dividend_dir is not None:
            raise ValueError("--master-only is incompatible with --dividend-dir")
        return dict(include_gru=False, include_of1=False, master_signals=args.master_signals or MASTER_SIGNALS)
    if args.team:
        return dict(include_gru=False, dividend_dir=args.dividend_dir or ROOT/"out/dividend_signals",
                    master_signals=args.master_signals or MASTER_SIGNALS)
    return dict(include_gru=not args.without_gru, dividend_dir=args.dividend_dir, master_signals=args.master_signals)


def packet_for(day, mode="fixed", *, gru_plan=None, of1_results=OF1_RESULTS, dividend_dir=None,
               include_gru=True, include_of1=True, master_signals=None):
    if not include_gru and (gru_plan is not None or (dividend_dir is None and master_signals is None)):
        raise ValueError("expected a dated MASTER or dividend signal and no GRU plan")
    if gru_plan is None:
        dates = calendar()
        index = dates.index(day)
        if not index:
            raise ValueError("missing prior session")
        prior = dates[index-1]
        if include_gru:
            cohorts = pd.read_csv(GRU / "results/annual_cohorts.csv").set_index("entry", verify_integrity=True)
            cohort = cohorts.loc[day]
            if cohort.signal != prior:
                raise ValueError("unexpected GRU signal date")
            selected = cohort.stocks.split(",")
    else:
        cohort = json.loads(gru_plan.read_text(encoding="utf-8-sig"))
        prior = cohort["signal_date"]
        if cohort["entry_date"] != day or cohort["holding_sessions"] != 5 or prior >= day:
            raise ValueError("incompatible GRU daily plan")
        selected = cohort["symbols"]
    ranks = {"gru": selected} if include_gru else {}
    pool = None
    for key in (OF1 if include_of1 else ()):
        file = of1_results / f"signals_{key.split('.')[1]}.parquet"
        frame = pd.read_parquet(file, filters=[("date", "=", prior)])
        if frame.empty or not np.isfinite(frame.score).all() or frame.ticker.duplicated().any():
            raise ValueError(f"missing or invalid {key} scores for {prior}")
        names = frame.sort_values(["score", "ticker"], ascending=[False, True]).ticker.str[2:].tolist()
        if pool is not None and set(names) != pool:
            raise ValueError("seed universes differ")
        ranks[key], pool = names, set(names)
    packet = dict(version=1, trade_date=day, signal_date=prior, mode=mode, rankings=ranks)
    if dividend_dir is not None:
        packet["dividend"] = json.loads((dividend_dir/f"{day}.json").read_text(encoding="utf-8-sig"))
        validate_dividend(packet, day, prior)
    packet["enabled"] = []
    if include_gru:
        packet["enabled"].append("gru")
    if include_of1:
        packet["enabled"].append("of1")
    if dividend_dir is not None:
        packet["enabled"].append("dividend")
    if master_signals is not None:
        ranks["master"] = master_candidates(master_signals, prior)
        packet["enabled"].append("master")
    validate_signals(packet, day, prior)
    return packet


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("day")
    cli.add_argument("output", type=Path)
    cli.add_argument("--mode", choices=("fixed", "rules", "llm"), default="llm")
    add_strategy_options(cli)
    cli.add_argument("--previous-performance",type=Path,help="Previous session's reconciled performance.json")
    cli.add_argument("--no-stock-review",action="store_true",help="Use budget allocation alone")
    cli.add_argument("--gru-plan", type=Path, help="JSON exported by the annual GRU daily planner")
    cli.add_argument("--of1-results", type=Path, default=OF1_RESULTS, help="Directory with five dated OF1 score files")
    args = cli.parse_args()
    packet = packet_for(args.day, args.mode, gru_plan=args.gru_plan, of1_results=args.of1_results,
                        **strategy_options(args))
    if args.previous_performance:
        perf = json.loads(args.previous_performance.read_text(encoding="utf-8-sig"))
        if read_performance(perf,packet["signal_date"],[*packet["enabled"],*TEAM_BUDGETS])[1]!="available":
            cli.error("Previous performance must reconcile and match the prior trading day and enabled strategies")
        packet["previous_performance"] = perf
    if args.no_stock_review:
        packet["stock_event_review"] = False
    write_json(args.output, packet)
