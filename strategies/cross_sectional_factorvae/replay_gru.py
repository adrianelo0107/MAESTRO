"""Replay annual GRU with the course fees and optional 100-share order rounding."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiment import EXECUTION, ROOT, digest, save_json

GRU = ROOT.parent / "cross_sectional_gru"
sys.path.insert(0, str(GRU))
from annual_backtest import score_years
from minute_oos import raw_execution_closes
from portfolio import simulate
from windows import CFG, Windows


def lot_values(provider,data,days,scores):
    values = np.full(data.bars.shape[:2],np.nan)
    values[days] = raw_execution_closes(provider,data,days,scores)*EXECUTION["trade_unit"]/EXECUTION["account"]
    return values


def main(qlib):
    cache = GRU/"artifacts/quarterly"
    published = GRU/"results"
    provenance = json.loads((published/"provenance.json").read_text(encoding="utf-8"))
    manifest = provenance["annual_walk_forward"]
    inputs = manifest["inputs_sha256"]
    for name, expected in inputs.items():
        if digest(GRU/name)!=expected:
            raise ValueError(f"GRU course replay inputs differ: {name}")
    for name in ("annual_nav.csv","annual_daily_ic.csv"):
        if digest(published/name)!=provenance["result_sha256"][name]:
            raise ValueError(f"GRU reference result differs: {name}")
    orig = pd.read_csv(published/"annual_nav.csv")
    with np.load(cache/"full.npz",allow_pickle=False) as archive:
        data = Windows(archive,"csi300")
    with np.load(cache/"minute_scoring.npz",allow_pickle=False) as archive:
        minute = Windows(archive,"csi300")
    days = np.flatnonzero(data.dates >= "2024-01-01")
    old_hash = inputs["artifacts/panel.npz"]
    scores, versions = score_years(data,minute,days,{2024:old_hash,2025:old_hash,2026:inputs["artifacts/quarterly/full.npz"]})
    np.testing.assert_array_equal(data.dates[days],orig.date)
    args = (data.dates,data.stocks,data.bars,scores,5,days[0],days[-1],CFG["top_k"])
    prior, prior_cohorts = simulate(*args)
    np.testing.assert_allclose(prior.nav,orig.annual,rtol=0,atol=2e-12)
    np.testing.assert_allclose(prior.fee,orig.annual_fee,rtol=0,atol=2e-12)
    fee_args = dict(fee=EXECUTION["open_cost"],sell_fee=EXECUTION["close_cost"])
    curve, cohorts = simulate(*args,**fee_args)
    pd.testing.assert_frame_equal(cohorts,prior_cohorts,check_dtype=False)
    uncertain = json.loads((cache/"panel_audit.json").read_text())["last_missing_limits"]
    bars = data.bars.copy()
    bars[days[-1],np.isin(data.stocks,uncertain),5:] = np.nan
    alternative, _ = simulate(*args[:2],bars,*args[3:],**fee_args)
    np.testing.assert_array_equal(curve.nav.iloc[:-1],alternative.nav.iloc[:-1])
    for name in ("cash","fee"):
        if not (curve[name]>=0).all():
            raise ArithmeticError(name)
    out = ROOT/"results"
    out.mkdir(exist_ok=True)
    curve.to_csv(out/"gru_course_nav.csv",index=False)
    save_json(out/"gru_course_execution.json",dict(published_nav_sha256=digest(published/"annual_nav.csv"),
              panel_sha256=inputs["artifacts/quarterly/full.npz"],
              buy_fee=fee_args["fee"],sell_fee=fee_args["sell_fee"],
              terminal_alt_nav_delta=float(alternative.nav.iloc[-1]-curve.nav.iloc[-1]),
              weights_sha256=versions.weights_sha256.tolist(),cohorts=len(cohorts)))
    print("GRU course-fee final NAV",curve.nav.iloc[-1], "published",prior.nav.iloc[-1],flush=True)
    if qlib is not None:
        lot = lot_values(qlib,data,days,scores)
        rounded, lot_cohorts = simulate(*args,lot_values=lot,**fee_args)
        calendar_fields = ["signal","entry","scheduled_exit","sleeve","stocks"]
        pd.testing.assert_frame_equal(lot_cohorts[calendar_fields],prior_cohorts[calendar_fields])
        alternative, _ = simulate(*args[:2],bars,*args[3:],lot_values=lot,**fee_args)
        np.testing.assert_array_equal(rounded.nav.iloc[:-1],alternative.nav.iloc[:-1])
        rounded.to_csv(out/"gru_lots_nav.csv",index=False)
        save_json(out/"gru_lots_execution.json",dict(trade_unit=EXECUTION["trade_unit"],cash=EXECUTION["account"],
                  terminal_alt_nav_delta=float(alternative.nav.iloc[-1]-rounded.nav.iloc[-1]),
                  end_overdue=float(rounded.overdue_value.iloc[-1]/rounded.nav.iloc[-1]),
                  qlib_calendar_sha256=digest(qlib/"calendars/day.txt")))
        print("GRU whole-lot final NAV",rounded.nav.iloc[-1],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qlib",type=Path,help="Qlib price and factor directory for 100-share replay")
    main(parser.parse_args().qlib)
