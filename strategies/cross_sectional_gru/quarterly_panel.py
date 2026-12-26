"""Extend the original training panel with the CUFEL minute tape, on one price scale."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from minute_oos import CACHE as MINUTE_CACHE, TAPE, aggregate_minutes, coverage, qlib_field
from windows import CFG, ROOT

OUT = ROOT / "artifacts/quarterly"


def scoring_inputs(qlib):
    """Use exactly the original minute lookback for 2026 signals, including late 2025."""
    dates, stocks, member = coverage()
    calendar = pd.Index((qlib / "calendars/day.txt").read_text().splitlines())
    pairs = pd.MultiIndex.from_product([dates, stocks], names=["date","symbol"])
    raw = aggregate_minutes(dates, stocks).set_index(["date","symbol"],verify_integrity=True).reindex(pairs)
    bars = raw[CFG["features"]].to_numpy(dtype=float).reshape(len(dates),len(stocks),5)
    factors = np.column_stack([qlib_field(qlib,calendar,("sh" if s.startswith("6") else "sz")+s,
                                          "factor",dates) for s in stocks])
    if ((bars[:,:,4] > 0) & ~(np.isfinite(factors) & (factors > 0))).any():
        raise ValueError("Missing minute-input adjustment factors")
    bars[:,:,:4] *= factors[:,:,None]
    bars[:,:,4] /= factors
    np.savez_compressed(OUT / "minute_scoring.npz", dates=dates.to_numpy(dtype=str),stocks=np.array(stocks),
                        bars=bars.astype(np.float32),csi300=member.to_numpy())


def raw_daily(date):
    path = OUT / "daily" / (date + ".parquet")
    if path.exists():
        return pd.read_parquet(path)
    frames = []
    for part in sorted((TAPE / "bars" / f"date={date}").glob("*.parquet")):
        frame = pq.ParquetFile(part).read(columns=["symbol","date_time",*CFG["features"]]).to_pandas()
        frame = frame[frame.symbol.str.startswith(("0", "3", "6"))]
        if frame.empty:
            continue
        frame.sort_values(["symbol", "date_time"], inplace=True)
        end = frame.groupby("symbol", sort=False).agg(close=("close","last"), volume=("volume","sum"),
                                                       last_time=("date_time","last"))
        prices = frame.loc[frame.volume > 0].groupby("symbol", sort=False).agg(
            high=("high","max"), open=("open","first"), low=("low","min"))
        frames.append(end.join(prices).loc[end.last_time.eq(f"{date} 15:00:00"), CFG["features"]])
    merged = pd.concat(frames, verify_integrity=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.parquet")
    merged.to_parquet(tmp)
    tmp.replace(path)
    return merged


def limits_2026(dates, required):
    sys.path.insert(0, str(ROOT.parents[1] / "research"))
    from download_minutes import query, save_parquet
    frames = []
    for month in sorted(set(d[:7] for d in dates)):
        segment = [d for d in dates if d.startswith(month)]
        first = pd.read_parquet(MINUTE_CACHE / f"limits_{month}.parquet")
        frames.append(first)
        names = sorted(map(str, required - set(first.symbol)))
        if names:
            cache = OUT / f"extra_limits_{month}.parquet"
            if not cache.exists():
                extra = query("market.stock.daily_limits", ("symbol","trading_date","up_limit","down_limit"),
                              pd.Timestamp(segment[0]).date(), pd.Timestamp(segment[-1]).date(), names)
                save_parquet(cache, extra)
            frames.append(pd.read_parquet(cache))
    result = pd.concat(frames, ignore_index=True)
    result["date"] = result.trading_date.astype(str)
    return result.set_index(["date","symbol"], verify_integrity=True)


def prepare(qlib):
    OUT.mkdir(exist_ok=True)
    with np.load(ROOT / "artifacts/panel.npz", allow_pickle=False) as f:
        old_dates, old_stocks, old_bars, old_members = (f[k] for k in ("dates","stocks","bars","csi300"))
    quality = json.loads((TAPE / "quality_report.json").read_text(encoding="utf-8"))
    cal = pd.Index((ROOT / "universes/day.txt").read_text().splitlines())
    dates = cal[(cal > old_dates[-1]) & (cal <= quality["last_date"])]
    if not quality["download_complete"] or not len(dates) or old_dates[-1] != "2025-12-31":
        raise ValueError("Incomplete source calendar")
    frames = []
    for i, d in enumerate(dates):
        frames.append(raw_daily(d))
        if i % 25 == 0:
            print("minute tape", i+1, "/", len(dates), flush=True)
    raw = pd.concat(frames, keys=dates, names=["date","symbol"], verify_integrity=True)
    stocks = pd.Index(sorted(set(old_stocks) | set(raw.index.get_level_values("symbol"))))
    pairs = pd.MultiIndex.from_product([dates, stocks], names=["date","symbol"])
    extra = np.full((len(dates),len(stocks),7), np.nan, np.float32)
    extra[:,:,:5] = raw.reindex(pairs)[CFG["features"]].to_numpy().reshape(len(dates),len(stocks),5)
    membership = pd.DataFrame(False, index=dates, columns=stocks)
    intervals = pd.read_csv(ROOT / "universes/csi300.txt", sep="\t", header=None, dtype=str)
    for code, begin, end in intervals.itertuples(index=False,name=None):
        if end >= dates[0] and begin <= dates[-1]:
            if code[2:] not in stocks:
                raise ValueError(f"Missing constituent {code}")
            membership.loc[begin:end,code[2:]] = True
    if not membership.sum(1).eq(300).all():
        raise ValueError("Invalid historical CSI 300 membership")
    names = set(old_stocks[old_members[old_dates >= "2024-01-01"].any(0)]) | set(stocks[membership.any()])
    limits = limits_2026(dates, names).reindex(pairs)
    extra[:,:,5:] = limits[["up_limit","down_limit"]].to_numpy().reshape(len(dates),len(stocks),2)
    cal_q = pd.Index((qlib / "calendars/day.txt").read_text().splitlines())
    if not dates.isin(cal_q).all():
        raise ValueError("Qlib does not cover the test")
    old_index = pd.Index(old_stocks)
    first_new, missing_factor, raw_mismatches = 0, [], 0
    checks = 0
    for j,s in enumerate(stocks):
        active = extra[:,j,4] > 0
        if not active.any():
            continue
        code = ("sh" if s.startswith("6") else "sz") + s
        directory = qlib / "features" / code
        if not (directory / "factor.day.bin").is_file():
            missing_factor.append((s, int(active.sum())))
            extra[:,j] = np.nan
            continue
        f = qlib_field(qlib, cal_q, code, "factor", dates)
        qclose = qlib_field(qlib, cal_q, code, "close", dates)
        available = np.isfinite(f) & (f > 0)
        if (active & ~available).any():
            missing_factor.append((s, int((active & ~available).sum())))
            extra[~available,j] = np.nan
        check = active & available & np.isfinite(qclose)
        raw_mismatches += int((abs(extra[check,j,3] - qclose[check]/f[check]) > .011).sum())
        checks += int(check.sum())
        # Original RiceQuant data is front-adjusted to its final date. Anchor the
        # new factor on the last overlapping traded close for each legacy stock.
        hist_col = old_index.get_indexer([s])[0]
        price_scale = 1.
        if hist_col >= 0:
            idx = np.flatnonzero((old_bars[:,hist_col,4] > 0) & (old_bars[:,hist_col,3] > 0))
            if len(idx):
                ref = qlib_field(qlib, cal_q, code, "close", old_dates[idx])
                valid = np.flatnonzero(np.isfinite(ref) & (ref > 0))
                if not len(valid):
                    raise ValueError(f"Cannot bridge historical and new prices for {s}")
                k = valid[-1]
                price_scale = float(old_bars[idx[k],hist_col,3]) / ref[k]
        else:
            first_new += 1
        factor = f * price_scale
        # Both feeds report raw volume in shares; front adjustment uses inverse price factor.
        extra[:,j,:4] *= factor[:,None]
        extra[:,j,4] /= factor
        extra[:,j,5:] *= factor[:,None]
    required_cols = stocks.get_indexer(sorted(names))
    valid = extra[:,required_cols,4] > 0
    unknown = valid & ~np.isfinite(extra[:,required_cols,5:]).all(2)
    if unknown[:-1].any():
        raise ValueError(f"Missing limit before the final session: {np.argwhere(unknown[:-1])[:5]}")
    # Empirical trade extremes bound uncertain executions on the final liquidation day.
    last_cols = required_cols[unknown[-1]]
    extra[-1,last_cols,5] = extra[-1,last_cols,0]
    extra[-1,last_cols,6] = extra[-1,last_cols,2]
    if any(s in names for s,_ in missing_factor):
        raise ValueError("Missing factor inside trading universe")
    n = len(old_dates)
    bars = np.full((n+len(dates),len(stocks),7), np.nan, np.float32)
    mask = np.zeros(bars.shape[:2],bool)
    orig = stocks.get_indexer(old_stocks)
    bars[:n,orig,:] = old_bars
    mask[:n,orig] = old_members
    bars[n:] = extra
    mask[n:] = membership.to_numpy()
    dest = OUT / "full.npz"
    temp = OUT / "full.tmp.npz"
    np.savez_compressed(temp, dates=np.r_[old_dates,dates.to_numpy()].astype(str),
                        stocks=np.array(stocks.tolist()), bars=bars, csi300=mask)
    temp.replace(dest)
    audit = dict(end=dates[-1], stocks=len(stocks), extra_dates=len(dates), new_symbols=first_new,
                 excluded_factor_pairs=missing_factor, checked_close=checks, raw_close_disagreements=raw_mismatches,
                 last_missing_limits=stocks[last_cols].tolist())
    (OUT / "panel_audit.json").write_text(json.dumps(audit, indent=2))
    print("panel ready", dest, audit | {"last_missing_limits": len(last_cols)}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qlib", type=Path)
    parser.add_argument("--scoring-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    scoring_inputs(args.qlib)
    if not args.scoring_only:
        prepare(args.qlib)
