"""Select and size one long-only portfolio from dated stock nominations."""
import numpy as np

TOP_K = 30
DROP = 5
GROSS = 0.98
MAX_WEIGHT = 0.06
MIN_WEIGHT = 0.01
LOOKBACK = 60
RISK_AVERSION = 4.0
ALPHA_SCALE = 0.0015


DUAL_METHODS = ("equal", "markowitz", "mv_cost", "core20", "core35", "core20_cost", "core35_cost")
DIVIDEND_NOMINAL_GROSS = 8 * MAX_WEIGHT
CORE_FRACTIONS = {"core20": .20, "core35": .35, "core20_cost": .20, "core35_cost": .35}
# Amortize one rebalance over five sessions when comparing its cost to daily utility.
BUY_COST, SELL_COST, COST_HORIZON = .00025, .00075, 5


def of1_top50(of1_rankings):
    if len(of1_rankings) != 5:
        raise ValueError("Expected five OF1 rankings")
    universe = set(of1_rankings[0])
    if len(universe) < 50 or any(len(r) != len(universe) or set(r) != universe for r in of1_rankings):
        raise ValueError("Inconsistent OF1 seed universes")
    rank_sum = dict.fromkeys(universe, 0)
    for ranking in of1_rankings:
        for rank, symbol in enumerate(ranking):
            rank_sum[symbol] += rank
    return sorted(universe, key=lambda s: (rank_sum[s], s))[:50]


def candidate_scores(of1_rankings, master, dividend):
    """Reproduce the archived three-strategy experiment."""
    if len(master) != 30 or len(set(master)) != 30:
        raise ValueError("Expected thirty distinct MASTER names")
    of1 = of1_top50(of1_rankings)
    scores = {}
    for column, ranking in enumerate([of1, master, sorted(set(dividend))]):
        for rank, symbol in enumerate(ranking):
            components = scores.setdefault(symbol, [0., 0., 0.])
            components[column] = 1. if column == 2 else 1. - rank / len(ranking)
    return scores


def dual_scores(of1_rankings, dividend):
    core = set(dividend)
    if len(core) > 8:
        raise ValueError("Expected at most eight dividend nominations")
    of1 = of1_top50(of1_rankings)
    scores = {s: (1. - rank / len(of1), float(s in core)) for rank, s in enumerate(of1)}
    scores.update({s: (0., 1.) for s in sorted(core - set(of1))})
    return scores


def shrink_covariance(history):
    if history.ndim != 2 or len(history) != LOOKBACK:
        raise ValueError("Expected 60 trailing daily return observations")
    finite = np.isfinite(history)
    values = np.clip(history, -.30, .30)
    counts = finite.sum(axis=0)
    values = np.where(finite, values, 0.)
    means = values.sum(axis=0) / np.maximum(counts, 1)
    deviations = np.where(finite, values - means, 0.) / np.sqrt(np.maximum(counts - 1, 1))
    sample = deviations.T @ deviations
    # Missing sessions do not supply zero returns. Thin histories receive extra diagonal risk.
    variance = np.maximum(sample.diagonal(), np.where(counts < 20, .03**2, .01**2))
    cov = .75 * sample
    np.fill_diagonal(cov, variance)
    return cov


def select_stocks(names, approved, held, alpha, cov, method, core=None):
    """Greedy equal-ticket mean/variance inclusion and up to five improving swaps."""
    original = np.array([s in held for s in names])
    chosen = original.copy()
    if chosen.sum() > TOP_K:
        raise ValueError("Opening portfolio exceeds 30 names")
    ticket = GROSS / TOP_K
    penalty = 0. if method == "equal" else RISK_AVERSION * ticket
    diagonal = cov.diagonal()
    while chosen.sum() < TOP_K:
        outsiders = np.flatnonzero(approved & ~chosen)
        if not len(outsiders):
            break
        if core is not None and core[outsiders].any():
            outsiders = outsiders[core[outsiders]]
        marginal = alpha - penalty * (cov[:, chosen].sum(axis=1) + diagonal/2)
        chosen[outsiders[np.argmax(marginal[outsiders])]] = True
    for _ in range(DROP):
        incumbents = np.flatnonzero(chosen & original)
        outsiders = np.flatnonzero(approved & ~chosen & ~original)
        if not len(incumbents) or not len(outsiders):
            break
        adding_core = core is not None and core[outsiders].any()
        if core is not None:
            incumbents = incumbents[~core[incumbents]]
            if not len(incumbents):
                break
            if adding_core:
                outsiders = outsiders[core[outsiders]]
        # Spend the available exits on stale nominations first.
        stale = incumbents[~approved[incumbents]]
        if len(stale):
            incumbents = stale
        cross = cov[:, chosen].sum(axis=1)
        marginal = alpha - penalty * cross
        variances = (diagonal[outsiders,None] + diagonal[incumbents]
                     - 2*cov[np.ix_(outsiders,incumbents)])
        gains = marginal[outsiders,None] - marginal[incumbents] - penalty*variances/2
        new, old = np.unravel_index(np.argmax(gains), gains.shape)
        if not adding_core and not len(stale) and gains[new,old] <= 1e-12:
            break
        chosen[incumbents[old]] = False
        chosen[outsiders[new]] = True
    return np.flatnonzero(chosen)


def bounded_equal(lower, upper, budget):
    if lower.sum() > budget + 1e-9:
        raise ValueError("Infeasible lower bounds")
    lo, hi = 0., MAX_WEIGHT
    for _ in range(45):
        mid = (lo + hi)/2
        if np.clip(mid, lower, upper).sum() > budget:
            hi = mid
        else:
            lo = mid
    return np.clip((lo + hi)/2, lower, upper)


def fit_weights(alpha, cov, lower, upper, optimize, *, opening=None, core=None, fraction=None, gross=GROSS):
    """Bounded weights with optional dividend exposure and asymmetric trading costs."""
    budget = min(gross, upper.sum())
    groups = [np.ones(len(alpha), dtype=bool)]
    budgets = [budget]
    if core is not None and core.any() and not core.all():
        core_budget = np.clip(budget * fraction, max(lower[core].sum(), budget - upper[~core].sum()),
                              min(upper[core].sum(), budget - lower[~core].sum()))
        groups = [core, ~core]
        budgets = [core_budget, budget - core_budget]
    weights = np.zeros(len(alpha))
    for group, amount in zip(groups, budgets):
        weights[group] = bounded_equal(lower[group], upper[group], amount)
    if not optimize:
        return weights
    # A cash-neutral transfer from the lowest to highest marginal utility has an exact line solution.
    gradient = alpha - RISK_AVERSION*(cov @ weights)
    for _ in range(5000):
        can_buy = weights < upper-1e-10
        can_sell = weights > lower+1e-10
        if not can_buy.any() or not can_sell.any():
            break
        buy_utility = sell_utility = gradient
        if opening is not None:
            buy_utility = gradient - np.where(weights >= opening - 1e-10, BUY_COST, -SELL_COST) / COST_HORIZON
            sell_utility = gradient - np.where(weights <= opening + 1e-10, -SELL_COST, BUY_COST) / COST_HORIZON
        gap = -np.inf
        for group in groups:
            if not (can_buy & group).any() or not (can_sell & group).any():
                continue
            b = np.argmax(np.where(can_buy & group, buy_utility, -np.inf))
            s = np.argmin(np.where(can_sell & group, sell_utility, np.inf))
            improvement = buy_utility[b] - sell_utility[s]
            if improvement > gap:
                buy, sell, gap = b, s, improvement
        if gap <= 1e-8:
            break
        curvature = RISK_AVERSION * (cov[buy,buy] + cov[sell,sell] - 2*cov[buy,sell])
        change = min(upper[buy]-weights[buy], weights[sell]-lower[sell], gap/max(curvature,1e-12))
        if opening is not None:
            if weights[buy] < opening[buy] - 1e-10:
                change = min(change, opening[buy] - weights[buy])
            if weights[sell] > opening[sell] + 1e-10:
                change = min(change, weights[sell] - opening[sell])
        weights[buy] += change
        weights[sell] -= change
        gradient -= RISK_AVERSION*change*(cov[:,buy]-cov[:,sell])
    else:
        raise ArithmeticError("Weight optimization did not converge")
    if abs(weights.sum()-budget)>1e-8 or (weights<lower-1e-8).any() or (weights>upper+1e-8).any():
        raise ArithmeticError("Infeasible optimized weights")
    return weights


def construct(scores, holdings, equity, prices, returns, method="markowitz"):
    """All inputs are as of the signal close. Returns is a date-by-symbol DataFrame."""
    gross = DIVIDEND_NOMINAL_GROSS if method == "equal_gross48" else GROSS
    if method == "equal_gross48":
        method = "equal"
    if method not in (*DUAL_METHODS, "risk_equal", "of1_only") or not np.isfinite(equity) or equity <= 0:
        raise ValueError("Invalid construction method or previous close equity")
    if method == "of1_only":
        scores = {s:(v[0],) for s,v in scores.items() if v[0] > 0}
    # A new holding must have room for one lot within the single-stock cap at the last close.
    candidates = {s for s in scores if prices.get(s, 0)>0 and
                  (s in holdings or 100*prices[s] <= MAX_WEIGHT*equity)}
    names = sorted(candidates | set(holdings))
    if not names:
        return {}, []
    if any(not np.isfinite(prices.get(s,np.nan)) or prices[s]<=0 for s in holdings):
        raise ValueError("Missing closing mark for an opening holding")
    approved = np.array([s in candidates for s in names])
    core = None
    if method in CORE_FRACTIONS:
        core = np.array([s in candidates and scores[s][-1] > 0 for s in names])
    alpha = ALPHA_SCALE*np.array([np.mean(scores[s]) if s in candidates else 0. for s in names])
    cov = shrink_covariance(returns.loc[:,names].to_numpy(dtype=float))
    selected = select_stocks(names, approved, holdings, alpha, cov, "equal" if method=="of1_only" else method, core)
    chosen = [names[i] for i in selected]
    upper = np.array([MAX_WEIGHT if s in candidates else min(MAX_WEIGHT,holdings[s]*prices[s]/equity) for s in chosen])
    lower = np.minimum(upper,[max(MIN_WEIGHT,100*prices[s]/equity) for s in chosen])
    # High-priced stocks can make the sum of one-lot targets exceed the total budget.
    # Execution rounds down in that case and leaves unfillable tickets in cash.
    if lower.sum()>gross:
        lower=np.minimum(upper,MIN_WEIGHT)
    cost_aware = method.endswith("_cost")
    opening = np.array([holdings.get(s,0)*prices[s]/equity for s in chosen]) if cost_aware else None
    weights = fit_weights(alpha[selected],cov[np.ix_(selected,selected)],lower,upper,
                          method=="markowitz" or cost_aware, opening=opening,
                          core=core[selected] if core is not None else None, fraction=CORE_FRACTIONS.get(method), gross=gross)
    return dict(zip(chosen,map(float,weights))), sorted(set(chosen)-candidates)
