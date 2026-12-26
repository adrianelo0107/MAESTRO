"""Aggregate the archived course minutes to raw daily OHLC, shares and CNY."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
TAPE = ROOT / "data/minute/2025-01-01_2026-11-12/bars"


def daily(directory):
    date = directory.name.removeprefix("date=")
    with duckdb.connect(config={"threads": 1}) as db:
        return db.execute("""
            SELECT symbol, ? AS date,
                arg_min(open, date_time) FILTER (WHERE volume > 0) AS open,
                max(high) FILTER (WHERE volume > 0) AS high,
                min(low) FILTER (WHERE volume > 0) AS low,
                arg_max(close, date_time) AS close, sum(volume) AS volume,
                sum(amount) AS amount, sum(amount) / sum(volume) AS vwap
            FROM read_parquet(?, hive_partitioning=false)
            WHERE left(symbol, 1) IN ('0', '3', '6')
            GROUP BY symbol
            HAVING max(date_time) = ? AND sum(volume) > 0
            ORDER BY symbol
        """, [date, (directory / "part-*.parquet").as_posix(), f"{date} 15:00:00"]).df()


def main(output, tape):
    directories = sorted(tape.glob("date=*"))
    if len(directories) != 450:
        raise ValueError(f"Expected all 450 archived sessions, found {len(directories)}")
    with ThreadPoolExecutor(max_workers=6) as pool:
        frames = []
        for i, frame in enumerate(pool.map(daily, directories), start=1):
            frames.append(frame)
            if i % 25 == 0:
                print(f"Aggregated {i}/{len(directories)} sessions", flush=True)
    result = pd.concat(frames, ignore_index=True)
    bad = (result.amount <= 0) | (result.vwap < result.low - .011) | (result.vwap > result.high + .011)
    print(f"{len(result):,} stock-days, {int(bad.sum()):,} VWAP failures", flush=True)
    if bad.mean() > .001:
        raise ValueError(result.loc[bad].head().to_string())
    result = result.loc[~bad]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.parquet")
    result.to_parquet(temporary, index=False)
    temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tape", type=Path, default=TAPE)
    options = parser.parse_args()
    main(options.output, options.tape)
