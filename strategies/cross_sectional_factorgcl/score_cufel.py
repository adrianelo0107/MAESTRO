"""Emit the FactorGCL Top 30 cohort for a course trading date."""
import argparse
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from arena_remote import RemoteResources
from arena_remote.environment import load_environment

from cufel_factor import UNIVERSES, plan_daily_cohort


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--entry-date",type=date.fromisoformat,required=True)
    p.add_argument("--budget",type=float,default=1.)
    p.add_argument("--qlib-dir",type=Path,default=UNIVERSES)
    a=p.parse_args()
    env=Path(__file__).resolve().parents[2]/".env"
    cfg=load_environment(env)
    with RemoteResources(cfg["ARENA_BASE_URL"],course_id=cfg["ARENA_COURSE_ID"],username=cfg["ARENA_USERNAME"],
                         password=cfg["ARENA_PASSWORD"],ca_file=(env.parent/cfg["ARENA_CA_FILE"]).resolve()) as port:
        ctx=SimpleNamespace(data=port.data,trading_date=a.entry_date,data_cutoff=port.data_cutoff)
        print(plan_daily_cohort(ctx,strategy_budget=a.budget,qlib_dir=a.qlib_dir).model_dump_json(indent=2))
