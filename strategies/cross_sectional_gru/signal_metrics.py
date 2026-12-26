"""Cross-sectional score statistics, equally weighted across valid signal dates."""
import numpy as np
import pandas as pd


def information_ratio(daily):
    valid = daily.dropna()
    dispersion = valid.std(ddof=0)
    return valid.mean() / dispersion if dispersion > 1e-12 else np.nan


def prediction_summary(daily_ic, daily_rank_ic):
    return {
        "IC": daily_ic.mean(), "ICIR": information_ratio(daily_ic),
        "RankIC": daily_rank_ic.mean(), "RankICIR": information_ratio(daily_rank_ic),
    }


def daily_correlations(scores, returns):
    # Rank both variables over the same stocks with an observed score and label.
    valid = np.isfinite(scores) & np.isfinite(returns)
    x = pd.DataFrame(np.where(valid, scores, np.nan))
    y = pd.DataFrame(np.where(valid, returns, np.nan))
    daily_ic = x.corrwith(y, axis=1)
    daily_rank_ic = x.rank(axis=1).corrwith(y.rank(axis=1), axis=1)
    return daily_ic, daily_rank_ic


def cross_sectional_summary(scores, returns):
    return prediction_summary(*daily_correlations(scores, returns))


def realized_panel(data, days, allowed, horizon):
    from windows import CFG

    column = CFG["horizons"].index(horizon)
    realized = np.full(allowed.shape, np.nan)
    for i, day in enumerate(days):
        stocks = np.flatnonzero(allowed[i])
        _, raw = data.targets(day, stocks)
        realized[i, stocks] = raw[:, column]
    return realized
