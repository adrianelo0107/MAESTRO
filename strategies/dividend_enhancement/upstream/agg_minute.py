# -*- coding: utf-8 -*-
"""
分钟线 → 日线聚合（本地 data/minute，5634 只 × 450 交易日，2025-01-02 ~ 2026-11-12）
- 日线口径：open=首根bar开、high/low=极值、close=末根bar收、volume/amount=求和
- pre_close：组内 ffill(close).shift(1)（停牌复牌日取停牌前最后收盘，与交易所昨收口径一致）
- 断点续传：按日期分片缓存，已聚合的日期跳过
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

SRC = Path(__file__).resolve().parents[3] / "data/minute/2025-01-01_2026-11-12/bars"
CACHE = Path(__file__).resolve().parent / "data_cache"
OUT = CACHE / "daily_from_minute"
OUT.mkdir(parents=True, exist_ok=True)


def agg_date(d: Path) -> pd.DataFrame:
    parts = [pd.read_parquet(p) for p in sorted(d.glob("part-*.parquet"))]
    df = pd.concat(parts, ignore_index=True)
    g = df.groupby("symbol", sort=True).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"), amount=("amount", "sum"),
    ).reset_index()
    g["trading_date"] = pd.Timestamp(d.name.split("=")[1])
    return g


def main():
    date_dirs = sorted(SRC.glob("date=*"))
    done = {f.stem.removeprefix("d_") for f in OUT.glob("d_*.parquet")}
    t0 = time.time()
    n = 0
    for i, d in enumerate(date_dirs):
        tag = d.name.split("=")[1]
        if tag in done:
            continue
        g = agg_date(d)
        g.to_parquet(OUT / f"d_{tag}.parquet")
        n += 1
        if n % 20 == 0:
            print(f"{n} new dates, {time.time()-t0:.0f}s elapsed", flush=True)

    # 合并 + pre_close
    parts = [pd.read_parquet(p) for p in sorted(OUT.glob("d_*.parquet"))]
    daily = pd.concat(parts, ignore_index=True)
    daily["trading_date"] = pd.to_datetime(daily["trading_date"])
    daily = daily.sort_values(["symbol", "trading_date"])
    daily["pre_close"] = daily.groupby("symbol")["close"].transform(
        lambda s: s.ffill().shift(1))
    daily.to_parquet(CACHE / "daily_from_minute.parquet", index=False)
    print(f"MERGED: {len(daily)} rows, {daily.symbol.nunique()} symbols, "
          f"{daily.trading_date.min().date()} ~ {daily.trading_date.max().date()}")


if __name__ == "__main__":
    main()
