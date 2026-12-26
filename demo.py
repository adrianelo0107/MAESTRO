"""Replay the MAESTRO presentation's market and netting example without the course SDK."""
import argparse
from datetime import date
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent / "submission"))
from portfolio_book import event_targets, risk_cap, settle, validate_book
from portfolio_rules import market_cap


def run(momentum, volatility, cautious, intraday_loss):
    symbol = "600001"
    equity = 1_000_000 * (1 - intraday_loss)
    account = SimpleNamespace(
        equity=equity,
        positions={symbol: SimpleNamespace(quantity=600, sellable_quantity=600)},
    )
    opening = {"master": {symbol: 600}}
    desired = {"master": {}, "of1.42": {symbol: 1000}}
    rules_cap = market_cap(momentum, volatility)
    planned = rules_cap - (.05 if cautious else 0)
    final_cap = risk_cap(planned, equity, 1_000_000)
    claims, target, _ = event_targets(
        desired, account, {symbol: 20.0}, {symbol: (True, True)}, final_cap, {}
    )
    ordered = target.get(symbol, 0) - account.positions[symbol].quantity
    # Simulate a full fill and reconcile the new per-strategy book with custody.
    closing = settle(opening, claims, target)
    validate_book(closing, date(2026, 11, 10), target)
    print(f"沪深 300 近 20 日收益 {momentum:+.1%}，年化波动率 {volatility:.1%}")
    print(f"规则上限 {rules_cap:.0%} → 盘前上限 {planned:.0%} → 盘中上限 {final_cap:.0%}")
    print(f"模拟股票 {symbol}  |  OF1 买入 1000 股，MASTER 卖出 600 股")
    print(f"账户净委托 {ordered:+d} 股  |  模拟成交后持有 {target.get(symbol, 0)} 股")
    print("策略账本与账户持股一致")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return20", type=float, default=-.04, help="20-session return, e.g. -0.04")
    parser.add_argument("--volatility", type=float, default=.25, help="Annualized volatility")
    parser.add_argument("--cautious", action="store_true", help="Simulate a cautious model decision")
    parser.add_argument("--loss", type=float, default=0., help="Intraday account loss, e.g. 0.04")
    args = parser.parse_args()
    if not (-1 <= args.return20 < float("inf") and 0 <= args.volatility < float("inf") and 0 <= args.loss < 1):
        parser.error("Check return, volatility and intraday loss. Use decimal fractions.")
    run(args.return20, args.volatility, args.cautious, args.loss)
