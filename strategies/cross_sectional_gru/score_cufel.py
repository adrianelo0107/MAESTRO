"""Query the real course port and produce the next cohort using a trained model."""
import argparse
from datetime import date
from pathlib import Path
from types import SimpleNamespace

from arena_remote import RemoteResources
from arena_remote.environment import load_environment

from cufel_strategy import ROOT, plan_daily_cohort


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--entry-date",required=True,type=date.fromisoformat)
    p.add_argument("--pool",choices=("csi300","all_a","csi800"),help="Defaults to the selected trading pool")
    override=p.add_mutually_exclusive_group()
    override.add_argument("--trained-on",choices=("csi300","all_a","csi800"),help="Use a legacy frozen model from the given pool")
    override.add_argument("--model-file",type=Path,help="Explicit inference checkpoint")
    p.add_argument("--horizon",type=int,choices=(1,5,10,20),help="Defaults to the selected holding period")
    p.add_argument("--budget",type=float,default=1.)
    p.add_argument("--qlib-dir",type=Path,default=ROOT/"universes")
    a=p.parse_args()
    env=ROOT.parents[1]/".env"
    conf=load_environment(env)
    with RemoteResources(conf["ARENA_BASE_URL"],course_id=conf["ARENA_COURSE_ID"],username=conf["ARENA_USERNAME"],
                         password=conf["ARENA_PASSWORD"],ca_file=(env.parent/conf["ARENA_CA_FILE"]).resolve()) as remote:
        ctx=SimpleNamespace(data=remote.data,trading_date=a.entry_date,data_cutoff=remote.data_cutoff)
        model_file=ROOT/"models"/(a.trained_on+".npz") if a.trained_on else a.model_file
        plan=plan_daily_cohort(ctx,model_file,a.pool,a.horizon,a.budget,a.qlib_dir)
        print(plan.model_dump_json(indent=2))

