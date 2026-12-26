"""Daily FactorGCL cohort for a CUFEL-Q StrategyContext."""
from pathlib import Path

if __package__:
    from .factor_inference import load_year, score_market
    from .industry import Industry
    from ..cross_sectional_gru.cufel_strategy import allocate_cohort, market_windows, planning_dates, pool_at
else:
    from factor_inference import load_year, score_market
    from industry import Industry
    from cufel_strategy import allocate_cohort, market_windows, planning_dates, pool_at

UNIVERSES=Path(__file__).resolve().parents[1]/"cross_sectional_gru/universes"


def plan_daily_cohort(context, strategy_budget=1., rollover_weight=None, qlib_dir=UNIVERSES):
    horizon=5
    days, expiry=planning_dates(context,horizon)
    signal=days[-1]
    model=load_year(signal)
    calendar=Path(qlib_dir)
    members=set(pool_at(context.data,"csi300",signal,calendar))
    market=pool_at(context.data,"all_a",signal,calendar)
    if not members.issubset(market):
        raise ValueError("Securities master does not cover the signal-date CSI 300")
    blocks=market_windows(context.data,days,market,model["features"].tolist())
    stocks,pred,_=score_market(blocks,model,signal,Industry())
    j=model["horizons"].tolist().index(horizon)
    candidates=[(s,score) for s,score in zip(stocks,pred[:,j]) if s in members]
    return allocate_cohort(candidates,signal,context.trading_date,expiry,horizon,len(members),
                           strategy_budget,rollover_weight)
