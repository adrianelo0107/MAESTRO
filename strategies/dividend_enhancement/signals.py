"""Generate dividend signals using prior-session CUFEL data and the teammate's selector."""
import argparse
from datetime import date
import json
from pathlib import Path

import pandas as pd
from upstream.backtest import DividendBacktest, _deadline, BETA_MIN, DIV_MIN_PERIODS, DIV_WIN, DIV_THRESHOLD, DIV_EVT_MAX

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "out/dividend_inputs"
META = ROOT / "data/minute/2025-01-01_2026-11-12/metadata"
GRU = ROOT / "strategies/cross_sectional_gru"


def statements(prefix, period, asof):
    df = pd.read_parquet(CACHE / f"{prefix}_{period}.parquet")
    declared = pd.to_datetime(df.DeclareDate, errors="coerce")
    df = df.loc[(df.Typrep == "A") & (declared.isna() | declared.le(asof))].copy()
    df["Stkcd"] = df.Stkcd.astype(str).str.zfill(6)
    for field in df.columns:
        if field.startswith(("A00","B00")):
            df[field] = pd.to_numeric(df[field], errors="coerce")
    return df.sort_values("DeclareDate", na_position="first").drop_duplicates("Stkcd", keep="last").set_index("Stkcd")


def fundamentals(prior):
    p = max(date(y,m,d) for y in (prior.year-1,prior.year) for m,d in [(3,31),(6,30),(9,30),(12,31)]
            if _deadline(date(y,m,d)) <= prior.date())
    a, b, fy = [statements("inc", x, prior) for x in (p, p.replace(year=p.year-1), date(p.year-1,12,31))]
    eq = statements("bal", p, prior)["A003000000"].astype(float)
    eps, profit, sales = "B003000000", "B002000000", "B001100000"
    def ttm(k):
        return a[k].astype(float) if p.month == 12 else a[k].astype(float)+fy[k].astype(float)-b[k].astype(float)
    return p, [{p: x} for x in [ttm(eps), ttm(profit), a[sales].astype(float)/b[sales].astype(float)-1,
                                   a[profit].astype(float)/b[profit].astype(float)-1, eq]]


def prepare(start, end, dest):
    days = (GRU / "universes/day.txt").read_text().splitlines()
    i, j = days.index(start), days.index(end)
    window = pd.to_datetime(days[i-253:j])  # ends on the session BEFORE the last trading decision
    limits = []
    for path in sorted(CACHE.glob("limits_*_*.parquet")):
        _, first, last = path.stem.split("_")
        if last >= str(window[0].date()) and first <= str(window[-1].date()):
            limits.append(pd.read_parquet(path))
    lim = pd.concat(limits).drop_duplicates()
    lim.trading_date = pd.to_datetime(lim.trading_date)
    lim = lim[lim.trading_date.isin(window)]
    if set(window) != set(lim.trading_date):
        raise ValueError("incomplete exchange-reference history")
    pre = lim.pivot(index="trading_date", columns="symbol", values="pre_close").astype(float)
    up = lim.pivot(index="trading_date", columns="symbol", values="up_limit").astype(float)
    raw = pd.read_parquet(ROOT / "out/of1/daily.parquet", columns=["symbol","date","close"])
    raw.date = pd.to_datetime(raw.date)
    # Include earlier raw history for the last pre-suspension close.
    close = raw.loc[raw.date <= window[-1]].pivot(index="date",columns="symbol",values="close")
    close = close.where(close > 0)
    old = close.ffill().shift(1).reindex(window)
    close = close.reindex(window)
    adjusted = close / pre.where(pre > 0) - 1
    raw_returns = close / old - 1
    events = adjusted - raw_returns
    events = events.mask((events <= DIV_THRESHOLD) | (events > DIV_EVT_MAX), 0.)
    mkt = pd.concat([pd.read_csv(GRU/"results"/f) for f in ("csi300_close.csv","csi300_close_2026.csv")])
    mkt.index = pd.to_datetime(mkt.date)
    market = mkt.close.sort_index().pct_change(fill_method=None).reindex(window)
    if market.isna().any():
        raise ValueError("missing index price in warmup")
    sec = pd.read_parquet(META/"securities.parquet")
    listed = pd.to_datetime(sec.listing_start_date)
    ended = pd.to_datetime(sec.listing_end_date, errors="coerce").astype("datetime64[ns]")
    dest.mkdir(parents=True,exist_ok=True)
    for ix in range(i,j+1):
        day, signal = days[ix], days[ix-1]
        t = pd.Timestamp(signal)
        monthly = day[:7] != signal[:7]
        current = close.loc[t].dropna()
        hit = current.ge(up.loc[t].reindex(current.index)-1e-9)
        packet = dict(trade_date=day, signal_date=signal, monthly=monthly, low_vol=[], value=[],
                      yesterday_up=current.index[hit].tolist())
        if monthly:
            stocks = sec.symbol[listed.le(t-pd.Timedelta(days=250)) & (ended.isna() | ended.gt(t))
                 & ~sec.symbol.str.startswith(("4","8","68","9")) & ~sec.name.str.contains(r"ST|\*|退",na=False)]
            band = up.loc[t] / pre.loc[t]
            excluded = band.index[band.between(1.02,1.08) & band.index.str.startswith(("60","00"))]
            univ = sorted(set(stocks).intersection(current.index).difference(excluded))
            r = adjusted.loc[:t].tail(252)
            m = market.loc[r.index]
            if len(r) != 252:
                raise ValueError("beta needs 252 prior sessions")
            prod = r.mul(m,axis=0)
            beta = ((prod.mean()-r.mean()*m.mean()) / m.var(ddof=0)).where(prod.count() >= BETA_MIN)
            e = events.loc[:t].tail(DIV_WIN)
            dy = e.sum(min_count=DIV_MIN_PERIODS)
            period, factors = fundamentals(t)
            low, value = DividendBacktest().select(t, univ, current, dy, beta, *factors, [period])
            packet.update(low_vol=low,value=value)
            print(day, "universe",len(univ),"financial period",period,"low_vol",low,"value",value,flush=True)
        (dest/f"{day}.json").write_text(json.dumps(packet,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start")
    parser.add_argument("end")
    parser.add_argument("--out",type=Path,default=ROOT/"out/dividend_signals")
    args = parser.parse_args()
    prepare(args.start,args.end,args.out)
