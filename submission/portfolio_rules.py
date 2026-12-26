"""Shared account rules for SDK execution and the offline demonstration."""
BOOST_FRACTION = .20
OF1 = tuple(f"of1.{seed}" for seed in range(42, 47))
MASTER_TOP_K = 30
STRATEGIES = ("gru", "master", *OF1)
SINGLE_CAP = .06
# Additional long-only sleeves use {symbol: weight-within-sleeve} under the daily packet's "targets".
TEAM_BUDGETS = {}


def symbol_ok(value):
    return isinstance(value, str) and len(value) == 6 and value.isascii() and value.isdigit()


SLEEVES = ("gru", "of1", "dividend")


def team_budgets(active, increase="none", decrease="none"):
    rest = 1. - sum(TEAM_BUDGETS.values())
    if (not 0 <= rest <= 1 or any(not 0 < v <= 1 for v in TEAM_BUDGETS.values())
            or any(k in (*STRATEGIES,*SLEEVES) or k.startswith("gru@") for k in TEAM_BUDGETS)):
        raise ValueError("invalid registered sleeve budgets")
    budgets = dict.fromkeys(active, 1./len(active))
    if increase != "none":
        budgets[increase] += .05
        budgets[decrease] -= .05
    if "of1" in budgets:
        of1 = budgets.pop("of1")
        budgets.update(dict.fromkeys(OF1, of1 / len(OF1)))
    return {**{k:rest*v for k,v in budgets.items()}, **TEAM_BUDGETS}


def market_cap(momentum, volatility):
    """Maximum stock exposure from the CSI 300 20-day return and annualized volatility."""
    if momentum >= 0:
        return .98
    return .70 if volatility > .22 else .85
