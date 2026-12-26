"""Freeze full CUFEL title snapshots for the sessions used by the replay's planning stage."""
import argparse
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile

from arena_remote import RemoteResources
from arena_remote.environment import load_environment
from arena_sdk.data import DataRequest

from signals import ROOT, calendar
from news import RESOURCE, FIELDS


def fetch(start, end):
    days = calendar()
    priors = [prior for prior,trade in zip(days,days[1:]) if start <= trade <= end]
    if not priors:
        raise ValueError("no trading sessions in requested range")
    folder = ROOT/"out/multi_strategy/news_archive"
    folder.mkdir(parents=True,exist_ok=True)
    cfg = load_environment(ROOT/".env")
    with RemoteResources(cfg["ARENA_BASE_URL"],course_id=cfg["ARENA_COURSE_ID"],
            username=cfg["ARENA_USERNAME"],password=cfg["ARENA_PASSWORD"],ca_file=ROOT/cfg["ARENA_CA_FILE"]) as api:
        for prior in priors:
            path = folder/f"eastmoney_{prior}.parquet"
            if path.exists():
                continue
            day = date.fromisoformat(prior)
            rows = api.data.query(DataRequest(resource_id=RESOURCE,fields=FIELDS,start_date=day,end_date=day)).read_all()
            if not rows.published_date.astype(str).eq(prior).all():
                raise ValueError("provider returned a date outside the request")
            with NamedTemporaryFile(dir=folder,delete=False) as handle:
                tmp = Path(handle.name)
            try:
                rows.to_parquet(tmp,index=False)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
            print(prior,len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start")
    parser.add_argument("end")
    args = parser.parse_args()
    fetch(args.start,args.end)
