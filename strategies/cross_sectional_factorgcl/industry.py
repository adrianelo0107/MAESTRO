"""Timestamped Shenwan L2 memberships, with isolated nodes for unknown classifications."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EVENTS = ROOT / "industry_events.csv"


def prepare(files):
    snapshots = []
    for path in files:
        frame = pd.read_excel(path, dtype={"股票代码": str}).rename(columns={
            "股票代码":"symbol", "计入日期":"effective", "更新日期":"updated", "行业代码":"industry"})
        frame = frame[frame.symbol.str.fullmatch(r"[036]\d{5}")].copy()
        frame["sector"] = frame.industry.astype(int) // 100
        for col in ("effective","updated"):
            frame[col] = pd.to_datetime(frame[col], errors="raise")
        if frame[["effective","updated","sector"]].isna().any().any():
            raise ValueError("Industry assignment missing timestamp or code")
        snapshots.append(frame[["symbol","effective","updated","sector"]])
    rows = pd.concat(snapshots).drop_duplicates()
    if rows.duplicated(["symbol","effective","updated"]).any():
        raise ValueError("Conflicting industry revision")
    rows["available"] = rows[["effective","updated"]].max(axis=1)
    # A revision timestamped after 15:00 is first usable at a subsequent close.
    rows["day"] = rows.available.dt.normalize()
    late = rows.available > rows.day + pd.Timedelta(hours=15)
    rows.loc[late,"day"] += pd.Timedelta(days=1)
    events = []
    for symbol, group in rows.sort_values(["day","effective","updated"]).groupby("symbol"):
        current_key, sector = None, None
        for row in group.itertuples(index=False):
            key = (row.effective, row.updated)
            if current_key is not None and key < current_key:
                continue
            current_key = key
            if row.sector != sector:
                events.append((symbol,row.day.strftime("%Y-%m-%d"),row.sector))
                sector = row.sector
    result = pd.DataFrame(events, columns=["symbol","available","sector"]).drop_duplicates(["symbol","available"],keep="last")
    result.to_csv(EVENTS,index=False)
    print(len(result), "events;", result.symbol.nunique(), "stocks;", result.sector.nunique(), "L2 codes")


class Industry:
    def __init__(self, path=EVENTS):
        frame = pd.read_csv(path, dtype={"symbol":str,"available":str})
        self.codes = sorted(frame.sector.unique().tolist())
        frame["column"] = np.searchsorted(self.codes, frame.sector)
        self.events = {s:(g.available.to_numpy(dtype=str),g.column.to_numpy(dtype=np.int16))
                       for s,g in frame.sort_values("available").groupby("symbol")}

    def panel(self, dates, stocks):
        labels = np.full((len(dates),len(stocks)),-1,dtype=np.int16)
        for j, symbol in enumerate(stocks):
            if symbol in self.events:
                days, cols = self.events[symbol]
                pos = np.searchsorted(days,dates,side="right")-1
                valid = pos>=0
                labels[valid,j] = cols[pos[valid]]
        return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshots", type=Path, nargs="+")
    prepare(parser.parse_args().snapshots)
