# -*- coding: utf-8 -*-
"""
baostock 补充数据（全市场，断点续传）：
  1. 复权因子事件：query_adjust_factor，2023-12-01 ~ 2026-11-12
     → fore_factor 用于日度复权因子序列 af(t) = fore(最后一个 date≤t 的除权事件)
     （2026-11-26 经官方前复权价校验：fore(D) 作用于 D 当日及之后的价格段；
      注意 ou_stock_pairs/fetch_adjust.py 的"作用于 D 之前"口径是错的，勿复用）
  2. 2024-06-01 ~ 2024-12-31 预热日线（原价 close/preclose）：
     股息率 TTM 的 250 日回看 + beta 60 日预热需要 2025 年之前的行情
     （分钟数据 2025-01-02 起；arena 个股日线仅 2026-07 起）
- 断点续传：progress 文件记录已完成 symbol；CSV 增量追加
- 单进程顺序拉取（baostock 限速），耗时约 1-2 小时，可中断后重跑
"""
import sys
import time
from pathlib import Path

import pandas as pd
import baostock as bs

sys.stdout.reconfigure(encoding="utf-8")

CACHE = Path(__file__).resolve().parent / "data_cache"
CACHE.mkdir(exist_ok=True)
FACTOR_CSV = CACHE / "bs_factors.csv"
WARM_CSV = CACHE / "bs_warmup_2024.csv"
PROG = CACHE / "bs_progress.txt"

F_START, F_END = "2023-12-01", "2026-11-12"   # 因子事件范围（股息率TTM 250 日回看需回溯至 2023-12）
W_START, W_END = "2023-12-01", "2024-12-31"   # 预热日线范围（含 beta 60 日预热）


def bs_code(sym: str) -> str:
    if sym[0] in ("6", "9"):
        return "sh." + sym
    if sym[0] == "8":
        return "bj." + sym
    return "sz." + sym


def main():
    # 股票清单：分钟数据覆盖的全部股票
    cov = pd.read_csv(Path(__file__).resolve().parents[3] / "data/minute/2025-01-01_2026-11-12/coverage_by_symbol.csv",
                      dtype={"symbol": str})
    cov["symbol"] = cov["symbol"].str.zfill(6)
    syms = sorted(cov["symbol"].tolist())

    done = set()
    if PROG.exists():
        done = set(PROG.read_text().splitlines())
    todo = [s for s in syms if s not in done]
    print(f"total={len(syms)} done={len(done)} todo={len(todo)}")

    lg = bs.login()
    if lg.error_code != "0":
        raise RuntimeError(f"baostock login failed: {lg.error_msg}")
    print("baostock login ok")

    f_rows, w_rows, n_new = [], [], 0
    t0 = time.time()
    for i, s in enumerate(todo):
        # 1) 复权因子事件
        rs = bs.query_adjust_factor(code=bs_code(s), start_date=F_START, end_date=F_END)
        if rs.error_code == "0":
            while rs.next():
                f_rows.append(rs.get_row_data())
        # 2) 预热日线（原价）
        rs2 = bs.query_history_k_data_plus(
            bs_code(s), "date,code,close,preclose",
            start_date=W_START, end_date=W_END, frequency="d", adjustflag="3")
        if rs2.error_code == "0":
            while rs2.next():
                w_rows.append(rs2.get_row_data())
        with open(PROG, "a", encoding="utf-8") as fp:
            fp.write(s + "\n")
        n_new += 1
        if n_new % 50 == 0:
            # 增量落盘
            if f_rows:
                pd.DataFrame(f_rows).to_csv(FACTOR_CSV, mode="a", header=not FACTOR_CSV.exists(),
                                            index=False, encoding="utf-8-sig")
                f_rows = []
            if w_rows:
                pd.DataFrame(w_rows).to_csv(WARM_CSV, mode="a", header=not WARM_CSV.exists(),
                                            index=False, encoding="utf-8-sig")
                w_rows = []
            el = time.time() - t0
            print(f"{n_new}/{len(todo)}  elapsed={el:.0f}s  rate={n_new/el*3600:.0f}/h  "
                  f"eta={(len(todo)-n_new)/(n_new/el)/3600:.1f}h", flush=True)
        time.sleep(0.02)
    # 收尾落盘
    if f_rows:
        pd.DataFrame(f_rows).to_csv(FACTOR_CSV, mode="a", header=not FACTOR_CSV.exists(),
                                    index=False, encoding="utf-8-sig")
    if w_rows:
        pd.DataFrame(w_rows).to_csv(WARM_CSV, mode="a", header=not WARM_CSV.exists(),
                                    index=False, encoding="utf-8-sig")
    bs.logout()
    print(f"DONE: {n_new} symbols")


if __name__ == "__main__":
    main()
