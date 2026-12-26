"""Build a shared, date-aligned panel using the supplied RiceQuant quotes and Qlib intervals."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "experiment.json").read_text())
OUT = ROOT / "artifacts"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def materialize(source):
    OUT.mkdir(exist_ok=True)
    provenance = json.loads((ROOT / "universes/provenance.json").read_text())
    for filename in ("csi300.txt", "csi800.txt", "day.txt"):
        key = next(k for k in provenance["extracted"] if k.endswith("/" + filename))
        if sha(ROOT / "universes" / filename) != provenance["extracted"][key]["sha256"]:
            raise ValueError(f"Qlib checksum mismatch: {filename}")
    parquet = pq.ParquetFile(source)
    idx = parquet.schema.names.index("date")
    latest = max(parquet.metadata.row_group(i).column(idx).statistics.max for i in range(parquet.num_row_groups))
    if pd.Timestamp(latest).strftime("%Y-%m-%d") != CFG["splits"]["test"][1]:
        raise ValueError(f"Review single-fold dates for data ending {latest}")
    calendar = np.array((ROOT / "universes/day.txt").read_text().splitlines(), dtype="datetime64[D]")
    if not np.all(calendar[1:] > calendar[:-1]):
        raise ValueError("Unsorted or duplicate calendar dates")
    start = calendar.searchsorted(np.datetime64(CFG["splits"]["train"][0])) - CFG["lookback"] + 1
    dates = calendar[start:calendar.searchsorted(np.datetime64(latest.date()), side="right")]
    codes = sorted(pq.read_table(source, columns=["order_book_id"]).column(0).unique().to_pylist())
    codes = [k for k in codes if (k.startswith("6") and k.endswith(".XSHG")) or
             (k.startswith(("0", "3")) and k.endswith(".XSHE"))]
    stocks = np.asarray([s[:6] for s in codes])
    lookup = pd.Index(codes)
    if len(stocks) != len(set(stocks)):
        raise ValueError("Ambiguous security code")
    columns = CFG["features"] + ["limit_up", "limit_down"]
    bars = np.full((len(dates), len(stocks), len(columns)), np.nan, np.float32)
    observed = np.zeros(bars.shape[:2], bool)
    for batch in parquet.iter_batches(columns=["date", "order_book_id", *columns]):
        df = batch.to_pandas()
        df = df.loc[(df.date >= pd.Timestamp(dates[0])) & (df.date <= pd.Timestamp(dates[-1]))]
        ids = lookup.get_indexer(df.order_book_id)
        df, ids = df.loc[ids >= 0], ids[ids >= 0]
        days = df.date.to_numpy(dtype="datetime64[D]")
        di = dates.searchsorted(days)
        if not np.array_equal(dates[di], days):
            raise ValueError("Quote outside the Qlib trading calendar")
        if df.duplicated(["date", "order_book_id"]).any() or observed[di, ids].any():
            raise ValueError("Duplicate stock/day")
        observed[di, ids] = True
        bars[di, ids] = df[columns].to_numpy(dtype=np.float32)
    if not observed.any(axis=1).all():
        raise ValueError("Market-wide missing price day")
    arrays = dict(dates=dates.astype(str), stocks=stocks, bars=bars)
    audit = {}
    for universe in ("csi300", "csi800"):
        mask = np.zeros(observed.shape, bool)
        intervals = pd.read_csv(ROOT / "universes" / (universe + ".txt"), sep="\t",
                                names=["symbol", "start", "end"], dtype=str)
        stock_idx = {s: j for j, s in enumerate(stocks)}
        absent = set()
        for symbol, first, last in intervals.itertuples(index=False, name=None):
            a, b = dates.searchsorted(np.datetime64(first)), dates.searchsorted(np.datetime64(last), side="right")
            if a < b:
                if symbol[2:] in stock_idx:
                    mask[a:b, stock_idx[symbol[2:]]] = True
                else:
                    absent.add(symbol)
        counts = mask.sum(axis=1)
        if counts.min() == 0 or absent:
            raise ValueError(f"Missing Qlib coverage for {universe}: {sorted(absent)}")
        arrays[universe] = mask
        audit[universe] = {"daily_range": [int(counts.min()), int(counts.max())],
                           "unique": int(mask.any(axis=0).sum())}
    dest = OUT / "panel.npz"
    temp = OUT / "panel.partial.npz"
    np.savez_compressed(temp, **arrays)
    temp.replace(dest)
    meta = dict(source=source.name, source_sha256=sha(source), panel_sha256=sha(dest),
                first=str(dates[0]), last=str(dates[-1]), columns=columns,
                shape=list(bars.shape), observed=int(observed.sum()), pools=audit,
                qlib=provenance["release"], calendar="Qlib trading dates", splits=CFG["splits"])
    (OUT / "panel.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    materialize(parser.parse_args().source)

