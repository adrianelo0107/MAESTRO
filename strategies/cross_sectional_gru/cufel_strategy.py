"""CUFEL-Q planning component. Input is StrategyContext.data; output is one new daily cohort."""
from datetime import datetime, time, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from arena_sdk.data import DataRequest
from arena_sdk.payload import DailyPlan

if __package__:
    from .inference import predict_windows
else:
    from inference import predict_windows

BEIJING = timezone(timedelta(hours=8))
ROOT = Path(__file__).resolve().parent
SELECTED = json.loads((ROOT / "selected_strategy.json").read_text(encoding="utf-8"))


class CohortPlan(DailyPlan):
    signal_date: str
    entry_date: str
    scheduled_exit: str
    holding_sessions: int
    universe_count: int
    scored_count: int
    sleeve_fraction: float
    symbols: tuple[str, ...]
    entry_weights: dict[str, float]  # fractions of total capital, only the newly entering sleeve


GRUCohort = CohortPlan


def read_data(port, resource, fields, days=None, symbols=None):
    args = {} if days is None else dict(start_date=days[0],end_date=days[-1])
    return port.query(DataRequest(resource_id=resource,fields=tuple(fields),symbols=symbols,**args)).read_all()


def pool_at(port, pool, day, qlib_dir):
    if pool=="all_a":
        sec = read_data(port,"reference.stock.securities",("symbol","listing_start_date","listing_end_date"))
        listed = pd.to_datetime(sec.listing_start_date)
        ended = pd.to_datetime(sec.listing_end_date)
        active = (listed<=pd.Timestamp(day)) & (ended.isna() | (ended>=pd.Timestamp(day)))
        return sorted(set(sec.loc[active & sec.symbol.str.match(r"^[036]\d{5}$"),"symbol"]))
    if pool not in ("csi300","csi800"):
        raise ValueError("Unknown universe")
    dates = (qlib_dir/"day.txt").read_text().splitlines()
    if str(day) not in dates:
        raise ValueError(f"Qlib snapshot lacks {day}; supply an updated calendar and constituent intervals")
    src = pd.read_csv(qlib_dir/f"{pool}.txt",sep="\t",header=None,names=["code","start","end"],dtype=str)
    codes = src.loc[(src.start<=str(day)) & (src.end>=str(day)),"code"]
    return sorted(set(codes.str[2:]))


def planning_dates(context, horizon):
    port = context.data
    cal = read_data(port,"reference.market.trading_calendar",("exchange","cal_date","is_open"))
    cutoff = context.data_cutoff.astimezone(BEIJING)
    sessions = sorted(set(cal.loc[(cal.exchange=="SSE") & (cal.is_open.astype(str)=="1"),"cal_date"]))
    if context.trading_date not in sessions:
        raise ValueError("Entry date is not an SSE trading session")
    exit_index = sessions.index(context.trading_date) + horizon
    if horizon not in (1,5,10,20) or exit_index >= len(sessions):
        raise ValueError("Unsupported or unobservable scheduled expiry")
    days = [d for d in sessions if d<context.trading_date]
    if len(days)<60 or datetime.combine(days[-1],time(15),tzinfo=BEIJING)>cutoff:
        raise ValueError("Previous closed session is outside the available history")
    return days[-60:], sessions[exit_index]


def market_windows(port, days, pool_stocks, features):
    for start in range(0,len(pool_stocks),96):
        symbols = tuple(pool_stocks[start:start+96])
        keys = ["trading_date","symbol"]
        bars = read_data(port,"market.stock.daily_bars",["symbol","trading_date",*features],days,symbols)
        factors = read_data(port,"market.stock.adjustment_factors",["symbol","trading_date","adjustment_factor"],days,symbols)
        aligned = bars.merge(factors,on=keys,how="inner",validate="one_to_one").set_index(keys)
        index = pd.MultiIndex.from_product([days,symbols],names=keys)
        frame = aligned.reindex(index)
        x = frame[features].to_numpy(dtype=np.float64).reshape(len(days),len(symbols),5)
        f = frame.adjustment_factor.to_numpy(dtype=np.float64).reshape(len(days),len(symbols))
        with np.errstate(divide="ignore",invalid="ignore"):
            relative = np.where(f>0,f,np.nan) / np.where(f[-1]>0,f[-1],np.nan)
            x[:,:,:4] *= relative[:,:,None]
            x[:,:,4] /= relative
        yield np.asarray(symbols), x.transpose(1,0,2).astype(np.float32)


def allocate_cohort(scores, signal_date, entry_date, exit_date, horizon, universe_count, strategy_budget, rollover_weight):
    if not np.isfinite(strategy_budget) or not 0 <= strategy_budget <= 1:
        raise ValueError("Strategy budget must be in [0,1]")
    if rollover_weight is not None and not 0 <= rollover_weight <= strategy_budget:
        raise ValueError("Rollover weight must fit within this strategy's budget")
    if len(scores)<30:
        raise ValueError(f"Only {len(scores)} eligible stocks returned by the course data port")
    symbols = tuple(s for s,_ in sorted(scores,key=lambda pair:(-pair[1],pair[0]))[:30])
    fraction = float(strategy_budget/horizon if rollover_weight is None else rollover_weight)
    return CohortPlan(signal_date=str(signal_date),entry_date=str(entry_date),
                     scheduled_exit=str(exit_date), holding_sessions=horizon,
                     universe_count=universe_count, scored_count=len(scores),
                     sleeve_fraction=fraction,symbols=symbols,entry_weights={s:fraction/30 for s in symbols})


def annual_weight(signal_date):
    year = signal_date.year
    folder = ROOT / SELECTED["model_directory"] / str(year)
    if not (folder/"complete.json").is_file():
        raise ValueError(f"No approved annual GRU weights for signal year {year}")
    meta = json.loads((folder/"complete.json").read_text(encoding="utf-8"))
    path = folder / "weights.npz"
    if (meta["year"] != year or meta["pool"] != SELECTED["training_pool"]
            or meta["validation_last_label"] >= str(signal_date)
            or hashlib.sha256(path.read_bytes()).hexdigest() != meta["weights_sha256"]):
        raise ValueError(f"Invalid annual GRU checkpoint for {year}")
    return path


def plan_daily_cohort(context, model_file=None, pool=None, horizon=None, strategy_budget=1., qlib_dir=None,
                      rollover_weight=None):
    """Prepare one cohort, selecting the annual GRU as of the signal close."""
    pool = pool or SELECTED["trading_pool"]
    if horizon is None:
        horizon = SELECTED["holding_sessions"]
    days, expiry = planning_dates(context, horizon)
    if model_file is None:
        model_file = annual_weight(days[-1]) if pool == SELECTED["trading_pool"] else ROOT/"models"/(pool+".npz")
    pool_stocks = pool_at(context.data,pool,days[-1],Path(qlib_dir or ROOT/"universes"))
    with np.load(model_file,allow_pickle=False) as archive:
        model = dict(archive)
    features = model["features"].tolist()
    if features != ["high","open","low","close","volume"] or horizon not in model["horizons"]:
        raise ValueError("Incompatible model or horizon")
    j = model["horizons"].tolist().index(horizon)
    scores = []
    for symbols, x in market_windows(context.data, days, pool_stocks, features):
        mask, pred = predict_windows(x, model)
        scores.extend(zip(symbols[mask].tolist(),pred[:,j].tolist()))
    return allocate_cohort(scores, days[-1], context.trading_date, expiry, horizon, len(pool_stocks),
                           strategy_budget, rollover_weight)

