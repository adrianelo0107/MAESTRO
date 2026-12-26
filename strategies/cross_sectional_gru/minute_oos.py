"""Evaluate the frozen GRU on daily bars aggregated from the project's 2026 minute tape."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from windows import CFG, ROOT, Windows
from inference import predict_windows
from portfolio import performance, simulate
from signal_metrics import cross_sectional_summary, realized_panel


TAPE = ROOT.parents[1] / "data/minute/2025-01-01_2026-11-12"
CACHE = ROOT / "artifacts/minute_oos_2026"
RESULTS = ROOT / "results"


def coverage():
    report = json.loads((TAPE / "quality_report.json").read_text(encoding="utf-8"))
    if not report["download_complete"]:
        raise ValueError("Minute download is incomplete")
    plan = json.loads((TAPE / "plan.json").read_text(encoding="utf-8"))
    calendar = pd.Index((ROOT / "universes/day.txt").read_text().splitlines())
    start = calendar.searchsorted("2026-01-01")
    end = calendar.get_loc(report["last_date"])
    dates = calendar[start - CFG["lookback"] + 1:end + 1]
    if not dates.isin(plan["dates"]).all():
        raise ValueError("Minute tape does not cover the complete market calendar")
    intervals = pd.read_csv(ROOT / "universes/csi300.txt", sep="\t", header=None,
                            names=["code", "first", "last"], dtype=str)
    intervals = intervals[(intervals["last"] >= calendar[start]) & (intervals["first"] <= dates[-1])]
    stocks = sorted(set(intervals.code.str[2:]))
    member = pd.DataFrame(False, index=dates, columns=stocks)
    for code, first, last in intervals.itertuples(index=False, name=None):
        member.loc[first:last, code[2:]] = True
    if not member.loc[calendar[start]:].sum(axis=1).eq(300).all():
        raise ValueError("Unexpected CSI 300 constituent count")
    return dates, stocks, member


def aggregate_minutes(dates, stocks):
    destination = CACHE / "daily_from_minutes.parquet"
    if destination.exists():
        return pd.read_parquet(destination)
    frames = []
    for i, date in enumerate(dates):
        minute = pd.read_parquet(TAPE / "bars" / f"date={date}", filters=[("symbol", "in", stocks)],
                                 columns=["symbol", "date_time", "open", "high", "low", "close", "volume"])
        minute = minute.sort_values(["symbol", "date_time"])
        if minute.empty or minute.duplicated(["symbol", "date_time"]).any():
            raise ValueError(f"Missing tape or duplicate bars on {date}")
        groups = minute.groupby("symbol", sort=False)
        daily = groups.agg(minutes=("close", "size"), last_time=("date_time", "last"),
                           close=("close", "last"), volume=("volume", "sum"))
        trades = minute.loc[minute.volume > 0]
        ohl = trades.groupby("symbol").agg(open=("open", "first"), high=("high", "max"), low=("low", "min"))
        daily = daily.join(ohl)
        daily.loc[~daily.last_time.eq(f"{date} 15:00:00"), ["open", "high", "low", "close", "volume"]] = np.nan
        frames.append(daily.assign(date=date).reset_index())
        if (i + 1) % 50 == 0:
            print("Aggregated", i + 1, "/", len(dates), flush=True)
    frame = pd.concat(frames, ignore_index=True)
    frame.to_parquet(destination, index=False)
    return frame


def course_limits(test_dates, stocks):
    # Use the course client's existing rate-limit, retry and credential handling.
    sys.path.insert(0, str(ROOT.parents[1] / "research"))
    from download_minutes import query, save_parquet

    frames = []
    for month, dates in pd.Series(test_dates).groupby(lambda i: test_dates[i][:7]):
        file = CACHE / f"limits_{month}.parquet"
        if not file.exists():
            raw = query("market.stock.daily_limits", ("symbol", "trading_date", "up_limit", "down_limit"),
                        pd.Timestamp(dates.iloc[0]).date(), pd.Timestamp(dates.iloc[-1]).date(), stocks)
            if raw.empty:
                raise ValueError(f"No course limits for {month}")
            save_parquet(file, raw)
        frames.append(pd.read_parquet(file))
    limits = pd.concat(frames, ignore_index=True)
    limits["date"] = limits.trading_date.astype(str)
    return limits.set_index(["date", "symbol"], verify_integrity=True)


def qlib_field(directory, calendar, code, field, dates):
    path = directory / "features" / code / f"{field}.day.bin"
    values = np.fromfile(path, dtype="<f4")
    offset = int(values[0])
    index = calendar[offset:offset + len(values) - 1]
    return pd.Series(values[1:], index=index).reindex(dates).to_numpy(dtype=float)


def raw_execution_closes(provider, data, days, scores):
    """Unadjusted CNY per share, aligned to the score dates and stock columns."""
    calendar = pd.Index((provider / "calendars/day.txt").read_text().splitlines())
    dates = pd.Index(data.dates[days])
    if not dates.isin(calendar).all():
        raise ValueError("Qlib does not cover the execution calendar")
    prices = np.full(scores.shape, np.nan)
    for col in np.flatnonzero(np.isfinite(scores).any(axis=0)):
        symbol = data.stocks[col]
        ticker = ("sh" if symbol.startswith("6") else "sz") + symbol
        adjusted = qlib_field(provider, calendar, ticker, "close", dates)
        factor = qlib_field(provider, calendar, ticker, "factor", dates)
        raw = np.divide(adjusted, factor, out=np.full(len(dates), np.nan), where=factor > 0)
        first_signal = np.flatnonzero(np.isfinite(scores[:, col]))[0]
        required = data.traded[days, col] & (np.arange(len(days)) > first_signal)
        if (required & ~(np.isfinite(raw) & (raw > 0))).any():
            raise ValueError(f"Missing unadjusted close for {symbol}")
        prices[:, col] = np.round(raw, 2)
    return prices


def check_daily_gaps(raw, qlib, cal, codes, dates, stocks):
    """For the sensitivity run only, fill missing traded days from CUFEL daily bars."""
    volume = np.column_stack([qlib_field(qlib, cal, code, "volume", dates) for code in codes])
    missing = ~(raw.volume.to_numpy().reshape(volume.shape) > 0) & (volume > 0)
    keys = raw.index[missing.ravel()]
    if not len(keys):
        return 0
    file = CACHE / "gap_course_daily.parquet"
    if not file.exists():
        from download_minutes import query, save_parquet
        frames = []
        for day in dates[missing.any(axis=1)]:
            tickers = np.array(stocks)[missing[dates.get_loc(day)]].tolist()
            date = pd.Timestamp(day).date()
            f = query("market.stock.daily_bars", ("symbol", "trading_date", *CFG["features"]), date, date, tickers)
            frames.append(f.assign(date=day))
        save_parquet(file, pd.concat(frames, ignore_index=True))
    supplement = pd.read_parquet(file).set_index(["date", "symbol"], verify_integrity=True)
    if set(supplement.index.to_list()) != set(keys.to_list()):
        raise ValueError("Daily supplement covers different stock-days than the missing tape")
    values = supplement.loc[keys, CFG["features"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid daily supplement")
    raw.loc[keys, CFG["features"]] = values
    return len(keys)


def run(qlib, dates, stocks, member, fill_daily_gaps=False):
    import hashlib
    from matplotlib import pyplot as plt

    test_dates = dates[dates >= "2026-01-01"]
    daily = aggregate_minutes(dates, stocks).set_index(["date", "symbol"], verify_integrity=True)
    limits = course_limits(test_dates, stocks)
    index = pd.MultiIndex.from_product([dates, stocks], names=["date", "symbol"])
    raw = daily.reindex(index)
    raw_limits = limits.reindex(index)
    shape = (len(dates), len(stocks))
    cal = pd.Index((qlib / "calendars/day.txt").read_text().splitlines())
    if not dates.isin(cal).all():
        raise ValueError("Qlib supplement does not cover the requested dates")
    codes = [("sh" if s.startswith("6") else "sz") + s for s in stocks]
    supplemented = check_daily_gaps(raw, qlib, cal, codes, dates, stocks) if fill_daily_gaps else 0
    bars = np.stack([raw[k].to_numpy(float).reshape(shape) for k in CFG["features"]] +
                    [raw_limits[k].to_numpy(float).reshape(shape) for k in ("up_limit", "down_limit")], axis=2)
    factors = np.column_stack([qlib_field(qlib, cal, code, "factor", dates) for code in codes])
    reference = np.column_stack([qlib_field(qlib, cal, code, "close", dates) for code in codes])
    traded = bars[:, :, 4] > 0
    complete_factor = np.isfinite(factors) & (factors > 0)
    if (traded & ~complete_factor).any():
        raise ValueError(f"Missing adjustment factors on {(traded & ~complete_factor).sum()} traded stock-days")
    needs_limits = traded & (dates >= "2026-01-01")[:, None]
    missing_limits = needs_limits & ~np.isfinite(bars[:, :, 5:]).all(axis=2)
    if missing_limits[:-1].any():
        raise ValueError("Unexpected price-limit gap before the final liquidation day")
    # At the final close there are exits only. A lower traded price proves the close
    # is above the lower limit (and a higher price proves the converse for buys).
    # For ambiguous closes, compare both fill bounds below.
    bars[:, :, 5] = np.where(missing_limits, bars[:, :, 0], bars[:, :, 5])
    bars[:, :, 6] = np.where(missing_limits, bars[:, :, 2], bars[:, :, 6])
    # Use the same multiplier on the raw close and its price limits to keep limit equality exact.
    price_error = np.abs(bars[:, :, 3] - reference / factors)
    for column in (0, 1, 2, 3, 5, 6):
        bars[:, :, column] *= factors
    bars[:, :, 4] /= factors
    data = Windows(dict(bars=bars, stocks=np.array(stocks), dates=dates.to_numpy(dtype=str),
                        csi300=member.to_numpy()), "csi300")
    days = np.flatnonzero(data.dates >= "2026-01-01")
    selected = json.loads((ROOT / "selected_strategy.json").read_text())
    horizon = selected["holding_sessions"]
    model_file = ROOT / "models" / (selected["training_pool"] + ".npz")
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    provenance = json.loads((RESULTS / "provenance.json").read_text(encoding="utf-8"))
    if selected["trading_pool"] != "csi300" or digest != provenance["models"][selected["training_pool"]]["inference_sha256"]:
        raise ValueError("Selection or frozen weights disagree with the published run")
    with np.load(model_file, allow_pickle=False) as archive:
        model = dict(archive)
    if model["features"].tolist() != CFG["features"] or int(model["lookback"]) != CFG["lookback"]:
        raise ValueError("Frozen model inputs do not match the minute-to-daily transformation")
    column = model["horizons"].tolist().index(horizon)
    scores = np.full((len(days), len(stocks)), np.nan)
    for i, day in enumerate(days):
        ids = np.flatnonzero(data.eligible[day])
        x = data.x[day - CFG["lookback"] + 1:day + 1, ids].transpose(1, 0, 2)
        keep, pred = predict_windows(x.astype(np.float32), model)
        if not keep.all() or not np.isfinite(pred).all() or len(ids) < CFG["top_k"]:
            raise ValueError(f"Invalid stock coverage on {data.dates[day]}")
        scores[i, ids] = pred[:, column]
    realized = realized_panel(data, days, data.eligible[days], horizon)
    metrics = cross_sectional_summary(scores, realized)
    curve, cohorts = simulate(data.dates, data.stocks, data.bars, scores, horizon,
                              days[0], days[-1], CFG["top_k"], CFG["one_way_fee"])
    if missing_limits.any():
        optimistic = data.bars.copy()
        optimistic[:, :, 5:][missing_limits] = np.nan
        upper, _ = simulate(data.dates, data.stocks, optimistic, scores, horizon,
                            days[0], days[-1], CFG["top_k"], CFG["one_way_fee"])
        pd.testing.assert_frame_equal(curve, upper)
    metrics.update(performance(curve, CFG["annual_days"]))
    bench = qlib_field(qlib, cal, "sh000300", "close", test_dates)
    if not np.isfinite(bench).all() or min(bench) <= 0:
        raise ValueError("Incomplete CSI 300 benchmark")
    curve["csi300"] = bench / bench[0]
    curve["candidates"] = np.isfinite(scores).sum(axis=1)
    benchmark_ret = curve.csi300.pct_change().dropna()
    metrics.update(start=test_dates[0], end=test_dates[-1], nav_dates=len(days), cohorts=len(cohorts),
                   warmup_start=dates[0], candidates_min=int(data.eligible[days].sum(1).min()),
                   candidates_max=int(data.eligible[days].sum(1).max()), benchmark_CR=curve.csi300.iloc[-1]-1,
                   benchmark_AR=curve.csi300.iloc[-1]**(CFG["annual_days"]/len(benchmark_ret))-1,
                   benchmark_SR=benchmark_ret.mean()/benchmark_ret.std()*np.sqrt(CFG["annual_days"]),
                   benchmark_MDD=(1-curve.csi300/curve.csi300.cummax()).max(), supplementary_stock_days=supplemented,
                   model_sha256=digest, raw_close_within_cent=float((price_error[traded] <= .011).mean()),
                   traded_stock_days=int(traded.sum()), nonstandard_minute_counts=int(daily.minutes.ne(241).sum()),
                   terminal_missing_limits=int(missing_limits.sum()),
                   missing_close_bar=int((~daily.last_time.str.endswith("15:00:00")).sum()))
    if fill_daily_gaps:
        pd.DataFrame([metrics]).to_csv(RESULTS / "minute_oos_2026_gap_check.csv", index=False)
        print(json.dumps(metrics, indent=2))
        return
    curve.to_csv(RESULTS / "minute_oos_2026_nav.csv", index=False)
    cohorts.to_csv(RESULTS / "minute_oos_2026_cohorts.csv", index=False)
    pd.DataFrame([metrics]).to_csv(RESULTS / "minute_oos_2026_metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for key, label in [("nav", "GRU Top 30 (net of fees)"), ("csi300", "CSI 300 price index")]:
        ax.plot(pd.to_datetime(curve.date), curve[key], label=label, linewidth=1.3)
    ax.set(title="CSI 300 | 2026 out-of-sample, 5-session cohorts", ylabel="Net asset value")
    ax.grid(alpha=.2)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(RESULTS / "minute_oos_2026.png", dpi=300)
    plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qlib", type=Path, help="Extracted Qlib snapshot root with calendars/ and features/")
    parser.add_argument("--prepare", choices=["minutes", "limits"])
    parser.add_argument("--check-daily-gaps", action="store_true",
                        help="Separate sensitivity run with CUFEL daily data for missing minute stock-days")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    dates, stocks, member = coverage()
    if args.prepare == "minutes":
        aggregate_minutes(dates, stocks)
    elif args.prepare == "limits":
        course_limits(dates[dates >= "2026-01-01"], stocks)
    elif args.qlib:
        run(args.qlib, dates, stocks, member, args.check_daily_gaps)
    else:
        parser.error("Supply --qlib for the backtest")
