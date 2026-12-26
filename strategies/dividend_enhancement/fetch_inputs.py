"""Cache CUFEL exchange reference prices and dated CSMAR statements for dividend signals."""
import argparse
from datetime import date
from pathlib import Path

import pandas as pd
from arena_remote import RemoteResources
from arena_remote.environment import load_environment
from arena_sdk.data import DataRequest

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "out/dividend_inputs"


def fetch(client, path, resource, fields, first, last):
    if path.is_file():
        return
    df = client.data.query(DataRequest(resource_id=resource, fields=fields,
        start_date=date.fromisoformat(first), end_date=date.fromisoformat(last))).read_all()
    if df.empty:
        raise ValueError(f"{resource} empty for {first}..{last}")
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    print(f"{path.name}: {len(df)}", flush=True)


def main(start, end):
    from upstream.backtest import _deadline
    CACHE.mkdir(parents=True, exist_ok=True)
    dates = (ROOT / "strategies/cross_sectional_gru/universes/day.txt").read_text().splitlines()
    first, last = dates.index(start), dates.index(end)
    if first < 254 or last < first:
        raise ValueError("insufficient warmup or invalid dates")
    cfg = load_environment(ROOT / ".env")
    with RemoteResources(cfg["ARENA_BASE_URL"], course_id=cfg["ARENA_COURSE_ID"],
        username=cfg["ARENA_USERNAME"], password=cfg["ARENA_PASSWORD"],
        ca_file=ROOT / cfg["ARENA_CA_FILE"]) as client:
        for ix in range(first, last+1):
            if dates[ix][:7] == dates[ix-1][:7]:
                continue
            prior = date.fromisoformat(dates[ix-1])
            periods = [date(y,m,d) for y in range(prior.year-1,prior.year+1)
                       for m,d in [(3,31),(6,30),(9,30),(12,31)]]
            report = max(p for p in periods if _deadline(p) <= prior)
            for p in {report, report.replace(year=report.year-1), date(report.year-1,12,31)}:
                fetch(client, CACHE/f"inc_{p}.parquet", "fundamental.csmar.income_statement",
                    ("Stkcd","Accper","Typrep","B001100000","B002000000","B003000000","DeclareDate"), str(p), str(p))
            fetch(client, CACHE/f"bal_{report}.parquet", "fundamental.csmar.balance_sheet",
                  ("Stkcd","Accper","Typrep","A003000000","DeclareDate"), str(report), str(report))
        # Trading-day chunks keep the full-market response under the course row limit.
        for i in range(first-253, last+1, 12):
            chunk = dates[i:min(i+12,last+1)]
            fetch(client, CACHE/f"limits_{chunk[0]}_{chunk[-1]}.parquet", "market.stock.daily_limits",
                  ("symbol","trading_date","pre_close","up_limit","down_limit"), chunk[0], chunk[-1])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("start")
    cli.add_argument("end")
    args = cli.parse_args()
    main(args.start, args.end)
