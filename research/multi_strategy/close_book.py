"""Rebuild next session's initialization JSON from an archived decision and the real closing account."""
import argparse
from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace

from signals import write_json
from agent import Plan
from portfolio_book import event_targets, propose, risk_cap, settle, totals, validate_book


def closing_packet(snapshot, outcome, closing, next_day):
    plan = Plan.model_validate(snapshot["plan"])
    if not date.fromisoformat(next_day) > date.fromisoformat(plan.trade_date):
        raise ValueError("next session must follow the decision date")
    old = snapshot["opening_book"]
    account = SimpleNamespace(equity=snapshot["equity"], positions={
        symbol: SimpleNamespace(quantity=pair[0], sellable_quantity=pair[1])
        for symbol, pair in snapshot["positions"].items()})
    before = {s:p.quantity for s,p in account.positions.items()}
    previous = plan.signal_date or snapshot.get("previous_session")
    if not previous or previous >= plan.trade_date:
        raise ValueError("decision snapshot needs a verified previous trading session")
    validate_book(old, date.fromisoformat(previous), before)
    if any(type(v) is not int or v <= 0 or v % 100 for v in closing.values()):
        raise ValueError("expected actual positive whole-lot closing shares")
    if outcome in ("rejected", "hold"):
        if before != closing:
            raise ValueError("closing positions changed without an executed order")
        book = old
    elif outcome in ("executed", "net_unchanged"):
        quotes, status = snapshot["quotes"], snapshot["permissions"]
        desired = propose(plan, old, account, quotes, status, snapshot.get("opened_limits",()),
                          snapshot.get("dividend_bases",{}))
        cap = risk_cap(plan.gross_cap, account.equity, snapshot["opening_equity"])
        desired,target,_ = event_targets(desired,account,quotes,status,cap,plan.stock_events,retain_lots=plan.retain_lots)
        # Sales are all-or-nothing, new purchases may be scaled down by the exchange.
        for s in set(before) | set(target) | set(closing):
            prior, wanted, current = before.get(s, 0), target.get(s, 0), closing.get(s, 0)
            if (wanted <= prior and current != wanted) or (wanted > prior and not prior <= current <= wanted):
                raise ValueError(f"actual quantity inconsistent with requested direction for {s}")
        if outcome == "net_unchanged" and not before == target == closing:
            raise ValueError("unexpected net trade")
        book = settle(old, desired, closing)
    else:
        raise ValueError("unknown or unconfirmed execution outcome")
    if totals(book) != closing:
        raise ValueError("unreconciled closing account")
    return dict(version=1, trade_date=next_day, as_of=plan.trade_date, book=book)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("snapshot", type=Path)
    cli.add_argument("closing", type=Path, help="Actual {symbol: shares} from the closing account")
    cli.add_argument("outcome", choices=("executed", "net_unchanged", "rejected", "hold"))
    cli.add_argument("next_day", help="Next date on the trading calendar")
    cli.add_argument("output", type=Path)
    opt = cli.parse_args()
    checkpoint = closing_packet(json.loads(opt.snapshot.read_text(encoding="utf-8")),
                                opt.outcome, json.loads(opt.closing.read_text(encoding="utf-8")), opt.next_day)
    write_json(opt.output, checkpoint)
