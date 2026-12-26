"""Attribute an actual close-to-close account change to strategies, including fees."""
import argparse
from collections import defaultdict
import json
from math import isclose, isfinite
from pathlib import Path


def attribute(day, opening_equity, closing_equity, opening_book, closing_book, opening_prices,
              closing_prices, decision_prices, trades, budgets):
    def by_stock(book):
        quantities = defaultdict(lambda:defaultdict(int))
        for sleeve, holdings in book.items():
            key = sleeve.split("@")[0].split(".")[0]
            if key not in budgets:
                raise ValueError("owner missing from strategy budgets")
            for s,n in holdings.items():
                quantities[s][key] += n
        return quantities

    before, after = by_stock(opening_book), by_stock(closing_book)
    fills = defaultdict(list)
    for trade in trades:
        if trade["direction"] not in ("buy","sell") or trade["quantity"]<=0 or trade["price"]<=0 or trade["fee"]<0:
            raise ValueError("invalid fill")
        fills[trade["symbol"]].append(trade)
    result = {key:dict(net_pnl=0.,fee=0.,budget=v) for key,v in budgets.items()}
    for s in sorted(set(before)|set(after)|set(fills)):
        delta = {k:after[s][k]-before[s][k] for k in budgets}
        net = sum(delta.values())
        rows = fills.get(s,[])
        if rows:
            signed = [r["quantity"]*(1 if r["direction"]=="buy" else -1) for r in rows]
            if sum(signed)!=net or sum(map(abs,signed))!=abs(net):
                raise ValueError("fills disagree with net stock changes")
            price = sum(r["price"]*r["quantity"] for r in rows)/abs(net)
            fee = sum(r["fee"] for r in rows)
        else:
            if net:
                raise ValueError("position changed without a fill")
            price = decision_prices[s] if any(delta.values()) else 0.
            fee = 0.
        total_on_side = sum(abs(q) for q in delta.values() if q*net>0)
        for key,q in delta.items():
            cost = fee*abs(q)/total_on_side if q*net>0 else 0.
            start = before[s][key]*opening_prices[s] if before[s][key] else 0.
            end = after[s][key]*closing_prices[s] if after[s][key] else 0.
            result[key]["fee"] += cost
            result[key]["net_pnl"] += end-start-q*price-cost
    pnl = sum(r["net_pnl"] for r in result.values())
    if not isfinite(pnl) or not isclose(pnl,closing_equity-opening_equity,rel_tol=0,abs_tol=.01):
        raise ValueError("strategy PnL does not reconcile to account equity")
    return dict(as_of=day,opening_equity=opening_equity,closing_equity=closing_equity,strategies=result,
                holdings={k:sorted(s for s in after if after[s][k]>0) for k in budgets})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("closing_inputs",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    result = attribute(**json.loads(args.closing_inputs.read_text(encoding="utf-8-sig")))
    args.output.write_text(json.dumps(result,allow_nan=False),encoding="utf-8")
