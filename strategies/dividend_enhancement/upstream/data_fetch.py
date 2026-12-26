# -*- coding: utf-8 -*-
r"""
红利策略回测数据拉取脚本
- 来源：CUFEL Q-Star 研究数据通道（arena_sdk / RemoteResources）
- 输出：data_cache/*.parquet，分片缓存，支持断点续传（已存在的片自动跳过）
- 用法：.venv\Scripts\python.exe data_fetch.py  （从本目录运行；.env 在 student-pack 包根）

拉取内容与边界（2026-11-26 实测）：
  1. trading_calendar（一次全量）
  2. securities（一次全量，5565 只）
  3. index.daily_bars：000015（上证红利，基准）、000300（beta 市场组合）；指数快照滞后 ~2 周
  4. daily_bars（open/close/pre_close）：2024-01-01 ~ 2026-11-25，按 20 交易日/片
  5. adjustment_factors：同步分片（股息率反推用）
  6. daily_limits（up/down_limit）：2024-01-01 ~ 2026-11-13（快照滞后，尾部缺失属预期）
  7. 财务报表：income_statement / balance_sheet，2024-03-31 ~ 2026-09-30 共 11 个报告期
     （2023 及更早无数据；DeclareDate 为空 → 用法定披露截止日规则近似）
"""
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
PACK = Path(__file__).resolve().parents[3]  # arena .env / ca.crt 所在包根
CACHE = ROOT / "data_cache"
CACHE.mkdir(exist_ok=True)

os.chdir(PACK)  # 关键：.env 与 ARENA_CA_FILE=./ca.crt 都按 cwd 解析

from arena_remote import RemoteResources  # noqa: E402
from arena_sdk.data import DataRequest  # noqa: E402

# ---------------- 参数 ----------------
D0 = date(2024, 1, 1)          # 行情/因子拉取起点（2025-01 回测的预热：股息率365天回看 + beta60日 + 财报TTM）
D1_BARS = date(2026, 11, 25)   # 个股日线/复权因子快照终点（实时）
D1_LIMITS = date(2026, 11, 13) # 涨跌停/指数快照终点（滞后 ~2 周，回测止于此）
CHUNK_DAYS = 20                # 每片交易日数（20天 × ~5700股 ≈ 11.4万行 < 20万上限）
RPT_DATES = [                  # 财务报表报告期（Accper），2023 及更早无数据
    date(2024, 3, 31), date(2024, 6, 30), date(2024, 9, 30), date(2024, 12, 31),
    date(2025, 3, 31), date(2025, 6, 30), date(2025, 9, 30), date(2025, 12, 31),
    date(2026, 3, 31), date(2026, 6, 30), date(2026, 9, 30),
]


def load(r, rid, fields, d0=None, d1=None, symbols=None):
    """查询并转 DataFrame；d0/d1 为 None 时不传日期过滤（trading_calendar/securities 不支持）"""
    req = dict(resource_id=rid, fields=fields)
    if d0 is not None and d1 is not None:
        req["start_date"], req["end_date"] = d0, d1
    if symbols:
        req["symbols"] = symbols
    return r.data.query(DataRequest(**req)).read_all()


def fetch(r, cache_name, rid, fields, d0=None, d1=None, symbols=None):
    """带缓存的单次拉取"""
    fp = CACHE / cache_name
    if fp.exists():
        df = pd.read_parquet(fp)
        print(f"[skip] {cache_name} ({len(df)} rows)")
        return df
    t0 = time.time()
    df = load(r, rid, fields, d0, d1, symbols)
    df.to_parquet(fp)
    print(f"[save] {cache_name} ({len(df)} rows, {time.time()-t0:.1f}s)")
    return df


def main():
    with RemoteResources.from_env(Path(".env")) as r:
        # 1. 交易日历（无日期过滤；全量一次）
        cal = fetch(r, "calendar.parquet", "reference.market.trading_calendar",
                    ("exchange", "cal_date", "is_open", "pretrade_date"))
        sse_open = cal[(cal["exchange"] == "SSE") & (cal["is_open"] == "1")]["cal_date"]
        trade_days = pd.to_datetime(sse_open).sort_values().reset_index(drop=True)
        print(f"SSE 交易日数={len(trade_days)} 范围={trade_days.min().date()}~{trade_days.max().date()}")

        # 2. 证券列表（无日期过滤；一次全量）
        sec = fetch(r, "securities.parquet", "reference.stock.securities",
                    ("symbol", "name", "exchange", "listing_start_date", "listing_end_date"))

        # 3. 指数：基准 000015 + 市场组合 000300（一次）
        idx = fetch(r, "index_bars.parquet", "market.index.daily_bars",
                    ("symbol", "trading_date", "close"),
                    D0, D1_LIMITS, symbols=("000015", "000300"))
        print("指数覆盖:", {s: (idx[idx.symbol == s]["trading_date"].min(),
                             idx[idx.symbol == s]["trading_date"].max()) for s in ("000015", "000300")})

        # 4. 涨跌停（2025-01-02 ~ 2026-11-13，快照滞后 2 周属预期）
        # 个股日线/复权因子不再从 arena 拉取：快照仅 2026-07 起，
        # 改用本地分钟数据（agg_minute.py）+ baostock 因子（fetch_bs.py）
        lim_td = [d.date() for d in trade_days if date(2025, 1, 2) <= d.date() <= D1_LIMITS]
        n_chunk = 0
        for i in range(0, len(lim_td), CHUNK_DAYS):
            chunk = lim_td[i:i + CHUNK_DAYS]
            name = f"limits_{chunk[0]:%Y%m%d}_{chunk[-1]:%Y%m%d}.parquet"
            if not (CACHE / name).exists():
                df = load(r, "market.stock.daily_limits",
                          ("symbol", "trading_date", "pre_close", "up_limit", "down_limit"),
                          chunk[0], chunk[-1])
                df.to_parquet(CACHE / name)
                print(f"[save] {name} ({len(df)} rows)")
                n_chunk += 1
            else:
                print(f"[skip] {name}")
        print(f"limits: 新拉 {n_chunk} 片")

        # 7. 财务报表：按报告期单期拉（范围查询会触发 DATA_INTERNAL_ERROR）
        for d in RPT_DATES:
            fetch(r, f"inc_{d:%Y%m%d}.parquet", "fundamental.csmar.income_statement",
                  ("Stkcd", "Accper", "Typrep", "B001100000", "B002000000", "B002000101", "B003000000"),
                  d, d)
            fetch(r, f"bal_{d:%Y%m%d}.parquet", "fundamental.csmar.balance_sheet",
                  ("Stkcd", "Accper", "Typrep", "A003000000", "A003100000"),
                  d, d)

    print("\nALL FETCH DONE")


if __name__ == "__main__":
    main()
