# -*- coding: utf-8 -*-
"""
红利指增策略本地回测引擎
========================================
原策略：聚宽文章 61657《红利可以抄底吗》(wywy1995)，月度调仓
数据源：
  1. 本地分钟数据聚合日线  data/minute（2025-01-02 ~ 2026-11-12，5634 只）→ data_cache/daily_from_minute.parquet
  2. baostock 复权因子事件 + 2023-12 预热日线 → data_cache/bs_factors.csv / bs_warmup_2024.csv
     （arena 个股日线/复权因子快照仅 2026-07 起，无法用于历史回测）
  3. arena 接口：涨跌停 daily_limits（2025-01 ~ 2026-11-13）、财报（2024-03-31 起）、
     基准 000015 上证红利 / 市场组合 000300（2024-01 ~ 2026-11-11）、证券列表
回测期：2025-01-02 ~ 2026-11-11（指数快照滞后 2 周，回测止于此）

与原策略的口径差异（已向用户确认，详见 README）：
  1. 股息率：复权因子反推（TTM 除息事件收益和），接口无每股分红表；
     单事件收益差 >15% 剔除（送转/配股等非现金事件污染）
  2. 扣非ROE → 普通 ROE（接口无扣非净利润字段）
  3. 公告日 DeclareDate 为空 → 法定披露截止日近似（Q1→4/30、中报→8/31、
     三季报→10/31、年报→次年4/30）；财务过滤自 2025-04-30 起生效
  4. 10:00 开板检查每日执行（与原策略 run_daily 一致），以当日开盘价近似 10:00 价
  5. 成交价用当日开盘价；涨停/一字跌停开盘不成交；除息日买入限价基准用交易所除权参考价
  6. 组合收益含分红再投资（复权口径），基准 000015 为价格指数；费用按原始成交金额计
  7. 北交所 92 段无 baostock 因子数据，从股票池剔除（原策略仅剔除 4/8/68 段）
  8. ST 时点判断：静态名称正则 + 主板当日涨跌停带宽修正（±5% 板识别时点 ST）
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import date

CACHE = Path(__file__).resolve().parent / "data_cache"

# ------------------- 回测参数 -------------------
INIT_CAP = 1_000_000.0
COMM_RATE = 0.0003        # 佣金（双边）
COMM_MIN = 5.0            # 最低佣金
STAMP_RATE = 0.0005       # 印花税（卖出，2023-08-28 减半后）
DIV_THRESHOLD = 0.002     # 除息事件最小日收益差（滤除价格/因子舍入噪声）
DIV_EVT_MAX = 0.15        # 单事件上限：现金分红单次极少超 15%；送转(10送2=16.7%起)/异常事件剔除
DIV_WIN, DIV_MIN_PERIODS = 250, 200   # TTM 股息率回看窗口
BETA_WIN, BETA_MIN = 252, 120         # beta 回看窗口（聚宽 jqfactor beta = 过去一年日收益回归）
LIST_MIN_DAYS = 250                   # 次新股过滤（上市满 250 天）
N_LOWVOL, N_VALUE = 5, 3              # 红利低波 / 红利价值 持仓数
TOP_DIV_PCT = 0.10                    # 股息率最高 10% 分位
DIV_MIN = 0.03                        # 股息率门槛 3%
BETA_KEEP = 0.50                      # beta 最低 50% 分位
PE_RANGE = (5.0, 50.0)
ROE_RANGE = (0.05, 1.0)               # 5% ~ 100%
REV_YOY_RANGE = (0.05, 1.0)
NP_YOY_RANGE = (0.10, 1.0)

# 法定披露截止日（近似公告日）
def _deadline(p: date) -> date:
    if p.month == 3:
        return date(p.year, 4, 30)
    if p.month == 6:
        return date(p.year, 8, 31)
    if p.month == 9:
        return date(p.year, 10, 31)
    return date(p.year + 1, 4, 30)  # 年报


# ------------------- 数据加载 -------------------
def load_price_panels():
    """合并预热日线(baostock, 2023-12~2024-12) 与 分钟聚合日线(2025-01~2026-11) → 宽表"""
    daily = pd.read_parquet(CACHE / "daily_from_minute.parquet")
    daily["symbol"] = daily["symbol"].astype(str).str.zfill(6)
    daily["trading_date"] = pd.to_datetime(daily["trading_date"])
    close_d = daily.pivot(index="trading_date", columns="symbol", values="close")
    open_d = daily.pivot(index="trading_date", columns="symbol", values="open")

    warm = pd.read_csv(CACHE / "bs_warmup_2024.csv", dtype=str)
    warm.columns = ["date", "code", "close", "preclose"]
    warm["symbol"] = warm["code"].str[-6:]
    warm["date"] = pd.to_datetime(warm["date"])
    close_w = warm.pivot(index="date", columns="symbol", values="close").astype(float)

    close = pd.concat([close_w, close_d]).sort_index()
    close = close[~close.index.duplicated(keep="last")]
    open_p = open_d.reindex(close.index)
    # 昨收口径：组内最近一次收盘（停牌复牌日取停牌前最后收盘）
    pre_close = close.ffill().shift(1)
    return close, open_p, pre_close


def load_af_panel(close):
    """baostock 复权因子事件 → 日度复权因子 af(t)，close_adj = close × af(t)。

    语义（2026-11-26 经 baostock 官方前复权价 qfq 实测验证）：
    foreAdjustFactor(D) 作用于 D **当日及之后**的价格段，fore(D_i) = Π_{j>i} e_j
    （其后所有事件因子的乘积；最后一次事件 fore=1.0）。
    因此 af(t) = fore(最后一个 date≤t 的事件)。
    注意：ou_stock_pairs/fetch_adjust.py 的「fore 作用于 D 之前」口径是错的（错位一个事件，
    除息日会测到下一次分红的股息率，引入未来函数）——本实现已纠正。

    t 早于首个在档事件 D1 的时段：af = e1 × fore(D1)，其中首事件因子
    e1 = 交易所除权参考价(D1) / close(D1-1)，由 baostock 预热 preclose（2024 及以前）
    或 arena 涨跌停表 pre_close（2025+）反推；无法反推时按 e1=1 处理（该事件分红不计入 TTM）。
    """
    fac = pd.read_csv(CACHE / "bs_factors.csv", dtype=str)
    fac.columns = ["code", "date", "fore", "back", "adjust"]
    fac["symbol"] = fac["code"].str[-6:]
    fac["date"] = pd.to_datetime(fac["date"], errors="coerce")
    fac["fore"] = pd.to_numeric(fac["fore"], errors="coerce")
    fac = fac.dropna(subset=["date", "fore"])
    fac = fac.drop_duplicates(subset=["symbol", "date"], keep="last")
    fac = fac[fac["symbol"].isin(close.columns)]

    # 交易所除权参考价面板：2024-12 及以前用 baostock 预热 preclose；2025+ 用 arena limits pre_close
    warm = pd.read_csv(CACHE / "bs_warmup_2024.csv", dtype=str)
    warm.columns = ["date", "code", "close", "preclose"]
    warm["symbol"] = warm["code"].str[-6:]
    warm["date"] = pd.to_datetime(warm["date"])
    exch_w = warm.pivot(index="date", columns="symbol", values="preclose").astype(float)
    _, _, pre_lim = load_limits_panel()
    exch_pre = pd.concat([exch_w, pre_lim]).sort_index()
    exch_pre = exch_pre[~exch_pre.index.duplicated(keep="last")]
    exch_pre = exch_pre.reindex(index=close.index)

    grid = close.index.values.astype("datetime64[ns]")
    cols, n_miss = {}, 0
    for s, f in fac.groupby("symbol"):
        f = f.sort_values("date")
        ev = f["date"].values.astype("datetime64[ns]")
        fo = f["fore"].values.astype(float)
        idx = np.searchsorted(ev, grid, side="right") - 1   # 最后一个 date≤t 的事件
        af = np.where(idx >= 0, fo[np.clip(idx, 0, len(fo) - 1)], np.nan)
        # t < D1 段：af = e1 × fore(D1)
        D1 = pd.Timestamp(ev[0])
        pos = close.index.searchsorted(D1)
        if pos > 0:
            c_prev = close.iloc[pos - 1][s]
            p_ex = exch_pre.at[D1, s] if D1 in exch_pre.index and s in exch_pre.columns else np.nan
            if pd.notna(c_prev) and pd.notna(p_ex) and c_prev > 0 and 0 < p_ex / c_prev <= 2:
                af[idx < 0] = (p_ex / c_prev) * fo[0]
            else:
                af[idx < 0] = fo[0]
                n_miss += 1
        else:
            af[idx < 0] = fo[0]
            n_miss += 1
        cols[s] = af
    if n_miss:
        print(f"[af] 首事件因子无法反推（按 e1=1 处理）: {n_miss} 只")
    af_panel = pd.DataFrame(cols, index=close.index)
    # 无除权事件的股票 af=1（复权价=原价）
    af_panel = af_panel.reindex(columns=close.columns).fillna(1.0).sort_index()
    return af_panel


def load_limits_panel():
    parts = [pd.read_parquet(p) for p in sorted(CACHE.glob("limits_*.parquet"))]
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset=["symbol", "trading_date"], keep="first")
    df["trading_date"] = pd.to_datetime(df["trading_date"])
    up = df.pivot(index="trading_date", columns="symbol", values="up_limit").sort_index()
    dn = df.pivot(index="trading_date", columns="symbol", values="down_limit").sort_index()
    pre = df.pivot(index="trading_date", columns="symbol", values="pre_close").sort_index()
    return up, dn, pre


def load_index_bars():
    idx = pd.read_parquet(CACHE / "index_bars.parquet")
    idx["trading_date"] = pd.to_datetime(idx["trading_date"])
    bench = idx[idx["symbol"] == "000015"].set_index("trading_date")["close"]
    mkt = idx[idx["symbol"] == "000300"].set_index("trading_date")["close"]
    return bench, mkt


def load_fundamentals():
    """CSMAR 三表（Typrep='A' 合并报表）→ 按报告期 dict；TTM/YoY 自 2025-03-31 起可算"""
    periods = sorted({date.fromisoformat(fp.stem.split("_")[1][:4] + "-" +
                                         fp.stem.split("_")[1][4:6] + "-" +
                                         fp.stem.split("_")[1][6:8])
                      for fp in CACHE.glob("inc_*.parquet")})
    eps, np_cum, rev, equity = {}, {}, {}, {}
    for p in periods:
        inc = pd.read_parquet(CACHE / f"inc_{p:%Y%m%d}.parquet")
        inc = inc[inc["Typrep"] == "A"].drop_duplicates(subset=["Stkcd"], keep="first").set_index("Stkcd")
        for k in ("B001100000", "B002000000", "B003000000"):
            inc[k] = pd.to_numeric(inc[k], errors="coerce")
        rev[p] = inc["B001100000"]
        np_cum[p] = inc["B002000000"]
        eps[p] = inc["B003000000"]
        bal = pd.read_parquet(CACHE / f"bal_{p:%Y%m%d}.parquet")
        bal = bal[bal["Typrep"] == "A"].drop_duplicates(subset=["Stkcd"], keep="first").set_index("Stkcd")
        equity[p] = pd.to_numeric(bal["A003000000"], errors="coerce")
    eps_ttm, np_ttm, rev_yoy, np_yoy = {}, {}, {}, {}
    for p in periods:
        if p < date(2025, 3, 31):
            continue
        sprev = date(p.year - 1, p.month, p.day)
        fyprev = date(p.year - 1, 12, 31)
        if p.month == 12:  # 年报：TTM = 全年
            eps_ttm[p] = eps[p]
            np_ttm[p] = np_cum[p]
        else:
            eps_ttm[p] = eps[p] + eps[fyprev] - eps[sprev]
            np_ttm[p] = np_cum[p] + np_cum[fyprev] - np_cum[sprev]
        rev_yoy[p] = rev[p] / rev[sprev] - 1
        np_yoy[p] = np_cum[p] / np_cum[sprev] - 1
    return sorted(eps_ttm.keys()), eps_ttm, np_ttm, rev_yoy, np_yoy, equity


# ------------------- 回测引擎 -------------------
class DividendBacktest:
    def __init__(self, start=date(2025, 1, 1), end=date(2026, 11, 11)):
        self.start, self.end = start, end
        self.cash = INIT_CAP
        self.shares = pd.Series(dtype=float)
        self.last_adj = pd.Series(dtype=float)
        self.trades_log = []
        self.nav = None
        self.bench_nav = None

    def select(self, P, univ, close_row, div_row, beta_row,
               eps_ttm, np_ttm, rev_yoy, np_yoy, equity, avail_periods):
        """交易日 P 收盘后选股（原策略 get_stock_list 逻辑）"""
        d = P.date()
        # --- 红利低波组：股息率最高10% 且 >3% → beta 最低一半 → 前5 ---
        # 原策略语义：分位只在「有分红记录」的股票上计算（无分红者不进分母）
        d_row = div_row.reindex(univ)
        cand = d_row[d_row > 0].dropna().sort_values(ascending=False)
        cand = cand.iloc[: max(1, int(TOP_DIV_PCT * len(cand)))]
        cand = cand[cand > DIV_MIN]
        b = beta_row.reindex(cand.index).dropna().sort_values()
        b = b.iloc[: max(1, int(BETA_KEEP * len(b)))]
        hldb = list(b.index[:N_LOWVOL])

        # --- 红利价值组：财务过滤 → 股息率最高10% 且 >3% → 前3 ---
        hljz = []
        for p in sorted(avail_periods, reverse=True):
            if _deadline(p) <= d:
                eps_s = eps_ttm[p].reindex(univ)
                np_s = np_ttm[p].reindex(univ)
                eq = equity[p].reindex(univ)
                rv = rev_yoy[p].reindex(univ)
                ny = np_yoy[p].reindex(univ)
                pe = close_row.reindex(univ) / eps_s
                mask = (pe.between(*PE_RANGE) & (np_s / eq).between(*ROE_RANGE)
                        & rv.between(*REV_YOY_RANGE) & ny.between(*NP_YOY_RANGE)
                        & d_row.notna())
                sel = [s for s, ok in zip(univ, mask.fillna(False)) if ok]
                d2 = div_row.reindex(sel)
                cand = d2[d2 > 0].dropna().sort_values(ascending=False)
                cand = cand.iloc[: max(1, int(TOP_DIV_PCT * len(cand)))]
                cand = cand[cand > DIV_MIN]
                hljz = list(cand.index[:N_VALUE])
                break
        return hldb, hljz

    def sell(self, S, s, px, px_raw=None):
        sh = self.shares.get(s, 0)
        if sh <= 0 or pd.isna(px):
            return
        # 费用按原始成交金额计（真实口径）；px 为复权价、px_raw 为原价
        raw = px_raw if pd.notna(px_raw) else px
        notional_raw = sh * raw
        fee = max(notional_raw * COMM_RATE, COMM_MIN) + notional_raw * STAMP_RATE
        self.cash += sh * px - fee
        self.trades_log.append((S, s, "SELL", sh, px, fee))
        self.shares[s] = 0

    def buy(self, S, s, px, budget, px_raw=None):
        sh = int(budget * 0.998 / (px * 100)) * 100   # 整手 + 留费用余量（复权口径等分预算）
        if sh <= 0:
            return
        raw = px_raw if pd.notna(px_raw) else px
        fee = max(sh * raw * COMM_RATE, COMM_MIN)
        self.cash -= sh * px + fee
        self.shares[s] = self.shares.get(s, 0) + sh
        self.trades_log.append((S, s, "BUY", sh, px, fee))

    def run(self):
        close, open_p, pre_close = load_price_panels()
        af = load_af_panel(close)
        up, dn, pre_l = load_limits_panel()
        bench, mkt = load_index_bars()
        avail_periods, eps_ttm, np_ttm, rev_yoy, np_yoy, equity = load_fundamentals()
        sec = pd.read_parquet(CACHE / "securities.parquet")
        sec["listing_start_date"] = pd.to_datetime(sec["listing_start_date"], errors="coerce")
        sec["listing_end_date"] = pd.to_datetime(sec["listing_end_date"], errors="coerce")

        # ---- 因子预计算（全网格，含预热段）----
        idx_days = close.index
        af_prev = af.shift(1)
        close_adj = close * af
        adj_ret = close * af / (pre_close * af_prev) - 1
        raw_ret = close / pre_close - 1
        div_evt = adj_ret - raw_ret
        div_evt[div_evt <= DIV_THRESHOLD] = 0.0   # 滤除噪声；NaN（缺因子/缺价）保留为 NaN，不计入有效天数
        div_evt[div_evt > DIV_EVT_MAX] = 0.0      # 剔除送转/配股等大事件（非现金分红）
        div_ttm = div_evt.rolling(DIV_WIN, min_periods=DIV_MIN_PERIODS).sum()

        mkt_ret = mkt.pct_change().reindex(idx_days)
        rm = adj_ret.rolling(BETA_WIN, min_periods=BETA_MIN).mean()
        r2m = (adj_ret ** 2).rolling(BETA_WIN, min_periods=BETA_MIN).mean()
        cov = adj_ret.mul(mkt_ret, axis=0).rolling(BETA_WIN, min_periods=BETA_MIN).mean() \
              - rm.mul(mkt_ret.rolling(BETA_WIN, min_periods=BETA_MIN).mean(), axis=0)
        mkt_rm = mkt_ret.rolling(BETA_WIN, min_periods=BETA_MIN).mean()
        mkt_var = mkt_ret.pow(2).rolling(BETA_WIN, min_periods=BETA_MIN).mean() - mkt_rm ** 2
        beta = cov.div(mkt_var, axis=0)

        bench = bench.reindex(idx_days).ffill()

        # ---- 回测交易日与信号日 ----
        common = idx_days[(idx_days >= pd.Timestamp(self.start)) & (idx_days <= pd.Timestamp(self.end))]
        pre_day = idx_days[idx_days < pd.Timestamp(self.start)][-1]
        firsts = pd.Series(common).groupby([common.year, common.month]).min()
        signal_days = [d for d in firsts]

        # 股票池过滤（静态部分在选股时动态判断）
        def universe(P):
            d = P.date()
            s = sec[
                (sec["listing_start_date"] <= pd.Timestamp(d) - pd.Timedelta(days=LIST_MIN_DAYS)) &
                (sec["listing_end_date"].isna() | (sec["listing_end_date"] > pd.Timestamp(d))) &
                (~sec["symbol"].str.startswith(("4", "8", "68", "9"))) &
                (~sec["name"].str.contains("ST|\\*|退", na=False, regex=True))
            ]["symbol"].tolist()
            # 主板 ST 时点修正（静态名称快照会误判历史状态）：用当日涨跌停带宽识别
            # 主板正常 ±10%（up_limit/pre_close≈1.10），ST ±5%（≈1.05）；300/688 板两者同为 ±20%，维持静态名称
            if P in up.index:
                up_row, pre_row, close_row = up.loc[P], pre_l.loc[P], close.loc[P]
                out = []
                for x in s:
                    if x[:2] not in ("60", "00"):
                        out.append(x)
                        continue
                    upx, prx = up_row.get(x), pre_row.get(x)
                    if pd.isna(upx) or pd.isna(prx) or prx <= 0:
                        out.append(x)   # 无涨跌停数据 → 静态名称兜底
                        continue
                    band = upx / prx
                    is_st_now = 1.02 < band < 1.08   # 当日 ±5% 板 → 时点 ST
                    if is_st_now:
                        continue                      # 当日确为 ST → 排除
                    out.append(x)                     # 当日非 ST → 即使快照名称带 ST 也放回
                s = out
            return [x for x in s if x in close.columns and pd.notna(close.at[P, x])]

        # ---- 主循环（单遍按日历顺序；10:00 开板规则每日执行，与原策略 run_daily 一致）----
        last_adj = close_adj.loc[pre_day].copy()
        nav_df = {}
        sig_set = set(signal_days)

        def mtm(d):
            # 停牌日（close_adj 为 NaN）沿用最后复权价，其余更新为当日复权收盘
            last_adj.update(last_adj.where(close_adj.loc[d].isna(), close_adj.loc[d]))
            return self.cash + (self.shares * last_adj.reindex(self.shares.index)).sum()

        base_val = mtm(pre_day)   # 初始状态（空仓）基准，必须在任何交易之前计算

        for d in common:
            P = idx_days[idx_days < d][-1]
            held = [s for s in self.shares.index if self.shares[s] > 0]
            up_P = up.loc[P] if P in up.index else pd.Series(dtype=float)
            up_d = up.loc[d] if d in up.index else pd.Series(dtype=float)
            dn_d = dn.loc[d] if d in dn.index else pd.Series(dtype=float)
            yest_limitup = [s for s in held
                            if pd.notna(close.at[P, s]) and pd.notna(up_P.get(s))
                            and close.at[P, s] >= up_P[s] - 1e-9]

            if d in sig_set:
                S = d
                # 选股（P 收盘后信息）
                univ = universe(P)
                hldb, hljz = self.select(P, univ, close.loc[P], div_ttm.loc[P], beta.loc[P],
                                         eps_ttm, np_ttm, rev_yoy, np_yoy, equity, avail_periods)
                targets = list(dict.fromkeys(hldb + hljz))
                sell_list = [s for s in held if s not in targets and s not in yest_limitup]

                # 开盘卖出（涨停/一字跌停开盘卖不出；停牌无开盘价跳过；退市按最后复权价清算）
                for s in sell_list:
                    px_raw = open_p.at[S, s] if s in open_p.columns else np.nan
                    if pd.isna(px_raw):
                        row = sec[sec["symbol"] == s]
                        if len(row) and pd.notna(row["listing_end_date"].iloc[0]) \
                                and row["listing_end_date"].iloc[0] <= S:
                            aS = af.at[S, s]
                            self.sell(S, s, last_adj.get(s),
                                      last_adj.get(s) / aS if pd.notna(aS) and aS > 0 else None)
                        continue
                    if pd.notna(up_d.get(s)) and px_raw >= up_d[s] - 1e-9:
                        continue
                    if pd.notna(dn_d.get(s)) and px_raw <= dn_d[s] + 1e-9:
                        continue
                    self.sell(S, s, close_adj.at[S, s] * (px_raw / close.at[S, s]), px_raw)

                # 开盘买入（限价 = 昨收×1.05；除息日昨收取交易所除权参考价；高开超限价或涨停开盘买不进）
                buy_list = [s for s in targets if s not in held]
                budget = self.cash / max(len(buy_list), 1)
                for s in buy_list:
                    px_raw = open_p.at[S, s] if s in open_p.columns else np.nan
                    if pd.isna(px_raw):
                        continue
                    aP, aS = af.at[P, s], af.at[S, s]
                    if pd.notna(aP) and pd.notna(aS) and abs(aS / aP - 1) > 1e-9:
                        base = close.at[P, s] * aP / aS   # 除权参考价 = 昨收 × 复权因子比
                    else:
                        base = close.at[P, s]
                    limit_px = round(base * 1.05, 2)
                    if px_raw > limit_px + 1e-9:
                        continue
                    if pd.notna(up_d.get(s)) and px_raw >= up_d[s] - 1e-9:
                        continue
                    self.buy(S, s, close_adj.at[S, s] * (px_raw / close.at[S, s]), budget, px_raw)

            # 10:00 开板规则（每日执行，与 run_daily(check_limit_up,'10:00') 一致；
            # 日频近似：以当日开盘价判断并成交）
            for s in yest_limitup:
                if self.shares.get(s, 0) <= 0:
                    continue
                px_raw = open_p.at[d, s] if s in open_p.columns else np.nan
                up_c = up_d.get(s)
                if pd.isna(px_raw) or pd.isna(up_c):
                    continue
                if px_raw < up_c - 1e-9:
                    self.sell(d, s, close_adj.at[d, s] * (px_raw / close.at[d, s]), px_raw)

            nav_df[d] = mtm(d)

        nav_df = pd.Series(nav_df, dtype=float).sort_index()
        self.nav = pd.concat([pd.Series({pre_day: 1.0}), nav_df / base_val])
        self.bench_nav = pd.concat([
            pd.Series({pre_day: 1.0}),
            bench.reindex(nav_df.index).ffill() / bench.loc[pre_day],
        ])
        self.trades = pd.DataFrame(self.trades_log,
                                   columns=["date", "symbol", "side", "shares", "px_adj", "fee"])
        return self.nav, self.bench_nav


# ------------------- 绩效指标 -------------------
def compute_metrics(nav: pd.Series, bench: pd.Series, ann=252):
    rp = nav.pct_change().dropna()
    rb = bench.pct_change().dropna()
    df = pd.concat([rp, rb], axis=1, join="inner").dropna()
    rp, rb = df.iloc[:, 0], df.iloc[:, 1]
    n = len(df)
    total_ret = nav.iloc[-1] / nav.iloc[0] - 1
    bench_ret = bench.iloc[-1] / bench.iloc[0] - 1
    annual = (1 + total_ret) ** (ann / n) - 1
    excess = total_ret - bench_ret
    beta_v = rp.cov(rb) / rb.var()
    alpha = (rp.mean() - beta_v * rb.mean()) * ann
    sharpe = rp.mean() / rp.std() * np.sqrt(ann) if rp.std() > 0 else np.nan
    win = (rp > rb).mean()
    max_dd = (nav / nav.cummax() - 1).min()
    ex = rp - rb
    ir = ex.mean() / ex.std() * np.sqrt(ann) if ex.std() > 0 else np.nan
    return {
        "策略收益": total_ret, "策略年化": annual, "超额收益": excess,
        "alpha": alpha, "beta": beta_v, "夏普": sharpe, "胜率": win,
        "最大回撤": max_dd, "信息比率": ir,
        "交易日数": n, "基准收益": bench_ret,
    }


if __name__ == "__main__":
    bt = DividendBacktest()
    nav, bench = bt.run()
    m = compute_metrics(nav, bench)
    for k, v in m.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
