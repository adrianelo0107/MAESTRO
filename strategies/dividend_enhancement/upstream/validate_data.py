# -*- coding: utf-8 -*-
"""
数据质量交叉校验：
  1. 分钟聚合日线 vs arena daily_bars（重叠期 2026-07 ~ 2026-11 抽样，验证聚合口径）
  2. baostock 预热 close vs 分钟聚合 close（2025-01 边界，验证跨源一致性）
  3. 复权因子面板基本合理性（af ∈ (0, 500]，除息日前后跳空消除检查）
"""
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "data_cache"
PACK = Path(__file__).resolve().parents[3]
os.chdir(PACK)

from arena_remote import RemoteResources  # noqa: E402
from arena_sdk.data import DataRequest  # noqa: E402

SAMPLE = ["600000", "000001", "600519", "000858", "601088", "600036", "000333", "601318"]


def main():
    daily = pd.read_parquet(CACHE / "daily_from_minute.parquet")
    daily["symbol"] = daily["symbol"].astype(str).str.zfill(6)
    daily["trading_date"] = pd.to_datetime(daily["trading_date"])

    # ---- 1. 与 arena daily_bars 对比（2026-07 起有数据）----
    print("== 1. 分钟聚合 vs arena daily_bars ==")
    with RemoteResources.from_env(Path(".env")) as r:
        df = r.data.query(DataRequest(
            resource_id="market.stock.daily_bars",
            fields=("symbol", "trading_date", "open", "close", "pre_close"),
            start_date=date(2026, 10, 8), end_date=date(2026, 11, 12),
            symbols=tuple(SAMPLE),
        )).read_all()
    df["trading_date"] = pd.to_datetime(df["trading_date"])
    mg = daily.merge(df, on=["symbol", "trading_date"], suffixes=("_min", "_arena"))
    for col in ("open", "close", "pre_close"):
        diff = (mg[f"{col}_min"] - mg[f"{col}_arena"]).abs()
        print(f"  {col:>9}: n={len(mg)} max_abs_diff={diff.max():.4f} mean={diff.mean():.6f}")

    # ---- 2. baostock 预热 vs 分钟聚合边界（2024-12-31 收盘 应 ≈ 2025-01-02 开盘）----
    print("== 2. baostock 预热 vs 分钟聚合边界 ==")
    warm = pd.read_csv(CACHE / "bs_warmup_2024.csv", dtype=str)
    warm.columns = ["date", "code", "close", "preclose"]
    warm["symbol"] = warm["code"].str[-6:]
    warm["date"] = pd.to_datetime(warm["date"])
    w_last = warm[warm["date"] == "2024-12-31"].set_index("symbol")["close"].astype(float)
    d_first = daily[daily["trading_date"] == "2025-01-02"].set_index("symbol")["open"]
    cmp = pd.concat([w_last, d_first], axis=1, join="inner").dropna()
    cmp.columns = ["bs_20241231", "min_open_20250102"]
    rel = ((cmp["min_open_20250102"] - cmp["bs_20241231"]) / cmp["bs_20241231"]).abs()
    print(f"  对比股票数={len(cmp)} 开盘vs昨收相对偏差: max={rel.max():.2%} mean={rel.mean():.4%} "
          f"|偏差|<=1%比例={(rel<=0.01).mean():.2%}")

    # ---- 3. 复权因子面板合理性 ----
    print("== 3. baostock 因子文件检查 ==")
    fac = pd.read_csv(CACHE / "bs_factors.csv", dtype=str)
    fac.columns = ["code", "date", "fore", "back", "adjust"]
    fac["fore"] = pd.to_numeric(fac["fore"], errors="coerce")
    fac["back"] = pd.to_numeric(fac["back"], errors="coerce")
    fac["symbol"] = fac["code"].str[-6:]
    print(f"  事件行数={len(fac)} 股票数={fac.symbol.nunique()} fore缺失={fac.fore.isna().sum()}")
    print(f"  fore 范围: {fac.fore.min():.4f} ~ {fac.fore.max():.4f}")
    if len(fac) == 0:
        print("  !! 因子文件为空，baostock 拉取可能尚未完成")

    # ---- 4. 复权因子语义基准校验（官方前复权价交叉验证，2026-11-26 评审确立的参考值）----
    print("== 4. af 语义校验（000001 平安银行，官方 qfq 基准）==")
    sys.path.insert(0, str(ROOT))
    from backtest import load_price_panels, load_af_panel, DIV_THRESHOLD, DIV_EVT_MAX
    close, open_p, pre_close = load_price_panels()
    af = load_af_panel(close)
    af_prev = af.shift(1)
    div_evt = (close * af / (pre_close * af_prev) - 1) - (close / pre_close - 1)
    div_evt[div_evt <= DIV_THRESHOLD] = 0.0
    div_evt[div_evt > DIV_EVT_MAX] = 0.0
    div_ttm = div_evt.rolling(250, min_periods=200).sum()
    s = "000001"
    d1 = pd.Timestamp("2024-06-14")
    d2 = pd.Timestamp("2024-10-10")
    print(f"  div_evt({d1.date()}) = {div_evt.at[d1, s]*100:.2f}%（官方基准 6.67%）")
    print(f"  div_evt({d2.date()}) = {div_evt.at[d2, s]*100:.2f}%（官方基准 2.14%）")
    print(f"  div_ttm(2024-12-31) = {div_ttm.at[pd.Timestamp('2024-12-31'), s]*100:.2f}%（官方基准 8.81%）")
    # 除息日复权收益连续性：事件日 adj_ret 不应有机械跳空（|adj_ret - raw_ret| 应为正股息率）
    ar = close * af / (pre_close * af_prev) - 1
    print(f"  adj_ret({d1.date()}) = {ar.at[d1, s]*100:.2f}%（应≈当日市场收益，无机械跳空）")


if __name__ == "__main__":
    main()
