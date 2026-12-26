"""Share ownership across GRU cohorts and OF1 portfolios in one real account."""
from collections import defaultdict
from datetime import date
from math import floor, fsum, isfinite

from portfolio_rules import BOOST_FRACTION, OF1, SINGLE_CAP, TEAM_BUDGETS, symbol_ok


def totals(book):
    quantities = defaultdict(int)
    for sleeve in book.values():
        for symbol, quantity in sleeve.items():
            quantities[symbol] += quantity
    return dict(quantities)


def validate_book(book, previous, positions):
    if not isinstance(book, dict):
        raise ValueError("invalid opening ledger")
    for key, sleeve in book.items():
        if key not in ("dividend","master","unified") and key not in OF1 and key not in TEAM_BUDGETS:
            if not key.startswith("gru@") or date.fromisoformat(key[4:]) > previous:
                raise ValueError("unknown sleeve or future cohort")
        if not isinstance(sleeve, dict) or not all(
            symbol_ok(k) and type(v) is int and v > 0 for k, v in sleeve.items()
        ):
            raise ValueError("invalid sleeve shares")
    if totals(book) != positions:
        raise ValueError("opening ledger differs from the real account")


def of1_selection(ranking, held, can_sell):
    rank = {s: i for i, s in enumerate(ranking)}
    outsiders = [s for s in ranking if s not in held][:max(0, 50 + 5 - len(held))]
    candidates = sorted((*held, *outsiders), key=lambda s: (rank.get(s, len(rank)), s))
    exits = {s for s in candidates[50:] if s in held and can_sell(s)}
    kept = {s: qty for s, qty in held.items() if s not in exits}
    return kept, outsiders[:max(0, 50-len(kept))]


def propose(plan, book, account, quotes, status, opened_limits=(), dividend_bases=None):
    """Return virtual desired shares. Retained shares drift until exit or risk reduction."""
    equity = account.equity
    if "unified" in plan.targets:
        desired = {}
        for symbol,weight in plan.targets["unified"].items():
            if symbol not in quotes:
                if symbol in account.positions:
                    raise ValueError("missing holding mark")
                continue
            qty = equity*weight/quotes[symbol]
            if symbol in plan.unified_carry:
                position = account.positions.get(symbol)
                qty = min(qty,position.quantity if position else 0)
            desired[symbol] = qty
        return {"unified":desired}
    excluded = {s for s,v in plan.stock_events.items() if v["action"]=="exclude"}
    def sellable(s):
        position = account.positions[s]
        return status.get(s, (False, False))[1] and (position.sellable_quantity or 0) >= position.quantity

    desired = {key: dict(sleeve) for key, sleeve in book.items()
               if key.startswith("gru@") and key[4:] >= plan.active_since}
    retained = sum(qty * quotes[s] for sleeve in desired.values() for s, qty in sleeve.items())
    budget = plan.budgets.get("gru", 0.) * equity
    ticket = min(budget/5, max(0., budget-retained)) / 30
    new = plan.rankings["gru"].split(",") if "gru" in plan.rankings else []
    if ticket > 0 and any(s not in quotes and s not in excluded for s in new):
        raise ValueError("missing GRU target reference")
    if new:
        desired["gru@" + plan.trade_date] = {s: ticket/quotes[s] for s in new
                                              if s in quotes and status.get(s, (False, False))[0]}
    for key in OF1:
        if key not in plan.rankings:
            desired[key] = dict(book.get(key, {}))
            continue
        kept, new = of1_selection(plan.rankings[key].split(","), book.get(key, {}), sellable)
        value = sum(qty * quotes[s] for s, qty in kept.items())
        budget = equity * plan.budgets[key]
        scale = min(1., budget/value) if value else 1.
        sleeve = {s: qty * scale for s, qty in kept.items()}
        ticket = .95 * max(0., budget-value) / len(new) if new else 0.
        if ticket > 0 and any(s not in quotes and s not in excluded for s in new):
            raise ValueError("missing OF1 target reference")
        sleeve.update({s: ticket/quotes[s] for s in new if s in quotes and status.get(s, (False, False))[0]})
        desired[key] = sleeve
    held = book.get("dividend", {})
    if "dividend" in plan.budgets:
        candidates = plan.dividend_candidates
        protected = set(plan.yesterday_up)
        opened = set(opened_limits)
        kept = {}
        for s, qty in held.items():
            exit_open = s in opened
            exit_month = plan.dividend_monthly and s not in candidates and s not in protected
            buy, sell = status.get(s, (False,False))
            if not ((exit_open and sellable(s)) or (exit_month and buy and sell and sellable(s))):
                kept[s] = qty
        value = sum(qty*quotes[s] for s,qty in kept.items())
        budget = equity*plan.budgets["dividend"]
        scale = min(1.,budget/value) if value else 1.
        sleeve = {s: qty*scale for s,qty in kept.items()}
        new = [s for s in candidates if s not in held] if plan.dividend_monthly else []
        ticket = max(0.,budget-value)/len(new) if new else 0.
        for s in new:
            base = (dividend_bases or {}).get(s)
            if base and s in quotes and quotes[s] <= round(base*1.05,2) and status.get(s,(False,False))[0]:
                sleeve[s] = ticket/quotes[s]
        desired["dividend"] = sleeve
    elif held:
        desired["dividend"] = dict(held)
    for key in (*TEAM_BUDGETS, "master"):
        if key not in plan.targets:
            if key in book:
                desired[key] = dict(book[key])
            continue
        weights = plan.targets[key]
        if any(s not in quotes and s not in excluded for s, w in weights.items() if w > 0):
            raise ValueError(f"missing {key} target reference")
        desired[key] = {s: equity * plan.budgets[key] * w / quotes[s] for s, w in weights.items() if w > 0 and s in quotes}
    return desired


def target_shares(desired, account, quotes, status, gross_cap, *, retain_lots=False):
    """Count lots once after netting. Reserve frozen holdings and cash before admitting new risk."""
    wanted = totals(desired)
    weights, lower = {}, {}
    for s in sorted(set(wanted) | set(account.positions)):
        price = quotes[s]
        position = account.positions.get(s)
        held = int(position.quantity) if position else 0
        buy, sell = status.get(s, (False, False))
        sellable = (position.sellable_quantity or 0) if position else 0
        locked = held - int(sellable // 100)*100 if sell else held
        target = min(wanted.get(s, 0), SINGLE_CAP * account.equity / price)
        if retain_lots and target > 0 and held >= 100 and 100*price <= SINGLE_CAP*account.equity:
            locked = max(locked,100)
        if not buy:
            target = min(target, held)
        lower[s] = locked * price
        weights[s] = max(locked, target) * price
    locked_value = fsum(lower.values())
    if retain_lots and locked_value > gross_cap*account.equity + .01:
        return None
    flexible = fsum(weights.values()) - locked_value
    scale = min(1., max(0., gross_cap * account.equity-locked_value)/flexible) if flexible > 0 else 0.
    quantities = {}
    for s in weights:
        market_value = lower[s] + scale * (weights[s]-lower[s])
        qty = floor(market_value / quotes[s] / 100 + 1e-10)*100
        if qty:
            quantities[s] = qty
    return quantities


def risk_cap(planned, equity, opening_equity):
    return min(planned, .60) if equity < .97 * opening_equity else planned


def event_targets(desired, account, quotes, status, cap, events, *, retain_lots=False):
    """Edit the one executable account target, then update the owners' claims for settlement."""
    baseline = target_shares(desired,account,quotes,status,cap)
    if "unified" in desired:
        if events:
            raise ValueError("unified targets already define the account")
        held = set(account.positions)
        if retain_lots and len(held-set(baseline))>5:
            # A retained last lot may round to zero at today's quote. Budget the lots
            # before scaling the other orders, while respecting the gross and name caps.
            protected = target_shares(desired,account,quotes,status,cap,retain_lots=True)
            if protected is not None:
                baseline = protected
        # Unsold or partly locked exits occupy real slots before new orders are admitted.
        remaining = len(held.intersection(baseline))
        entrants = sorted(set(baseline)-held,key=lambda s:(-desired["unified"][s]*quotes[s],s))
        for s in entrants[max(0,30-remaining):]:
            del baseline[s]
        if len(held-set(baseline))>5:
            # An exceptional lot/risk conflict must not liquidate an extra name.
            baseline = {s:int(p.quantity) for s,p in account.positions.items()}
        # One account has one owner, including frozen positions during a switch of modes.
        return {"unified":dict(baseline)},baseline,baseline
    if not events:
        return desired,baseline,baseline
    target = dict(baseline)
    claims = {k:dict(v) for k,v in desired.items()}
    wanted = totals(desired)
    increases = {}
    for s,event in events.items():
        if event["action"]=="exclude":
            p = account.positions.get(s)
            locked = int(p.quantity) if p else 0
            if p and status.get(s,(False,False))[1]:
                locked -= int((p.sellable_quantity or 0)//100)*100
            if locked:
                target[s] = locked
            else:
                target.pop(s,None)
            for sleeve in claims.values():
                sleeve.pop(s,None)
        elif (event["action"]=="boost" and 0<baseline.get(s,0)<=wanted.get(s,0)+1e-8
              and status.get(s,(False,False))[0]):
            n = baseline[s]
            increases[s] = max(0.,min(n*BOOST_FRACTION,SINGLE_CAP*account.equity/quotes[s]-n))
    room = max(0.,cap*account.equity-fsum(n*quotes[s] for s,n in target.items()))
    incremental = fsum(n*quotes[s] for s,n in increases.items())
    scale = min(1.,room/incremental) if incremental else 0.
    for s,n in increases.items():
        extra = floor(n*scale/100+1e-10)*100
        if extra:
            target[s] += extra
            ratio = target[s]/baseline[s]
            for sleeve in claims.values():
                if s in sleeve:
                    sleeve[s] *= ratio
    return claims,target,baseline


def split_shares(count, claims):
    """Largest remainders, with deterministic ties. Only the total must be a board lot."""
    positive = {k: v for k, v in claims.items() if v > 0}
    if count == 0:
        return {}
    total = fsum(positive.values())
    if not isfinite(total) or total <= 0:
        raise ValueError("shares without an owner")
    exact = {k: count * v / total for k, v in positive.items()}
    result = {k: floor(v) for k, v in exact.items()}
    order = sorted(exact, key=lambda k: (result[k]-exact[k], k))
    for key in order[:count-sum(result.values())]:
        result[key] += 1
    return {k: v for k, v in result.items() if v}


def settle(old, desired, actual):
    """Preserve shared retained shares first, then allocate remaining fills or blocked exits."""
    result = defaultdict(dict)
    keys = sorted(set(old) | set(desired))
    for s, qty in actual.items():
        before = {k: old.get(k, {}).get(s, 0) for k in keys}
        want = {k: desired.get(k, {}).get(s, 0.) for k in keys}
        stay = {k: min(before[k], want[k]) for k in keys}
        kept = split_shares(min(qty, floor(fsum(stay.values()))), stay)
        remaining = qty - sum(kept.values())
        extra = {k: max(0., want[k]-kept.get(k, 0)) for k in keys}
        new = split_shares(min(remaining, round(fsum(extra.values()))), extra)
        remaining -= sum(new.values())
        residual = {k: max(0, before[k]-kept.get(k, 0)-new.get(k, 0)) for k in keys}
        rest = split_shares(remaining, residual if any(residual.values()) else want)
        for key in keys:
            amount = kept.get(key, 0) + new.get(key, 0) + rest.get(key, 0)
            if amount:
                result[key][s] = amount
    if totals(result) != actual:
        raise ValueError("attribution does not reconcile")
    return dict(result)
