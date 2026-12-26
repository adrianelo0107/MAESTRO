"""Replay the annual GRU with a daily Top30/Drop5 account at the following close."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arena_sdk.daycheck._exchange import FillRules

from annual_backtest import score_years
from minute_oos import raw_execution_closes
from portfolio import simulate
from quarterly_backtest import CACHE, RESULTS, digest
from signal_metrics import daily_correlations, prediction_summary, realized_panel
from windows import ROOT, Windows


CAPITAL = 1_000_000
TOP_K = 30
DROP = 5
RISK_DEGREE = 0.95
OUT = RESULTS / "top30_drop5"
BASE = ROOT.parent / "cross_sectional_factorvae/results"


def plan(scores, shares):
    """Rank yesterday's holdings and the best outsiders; a tie favors lower stock code."""
    held = np.flatnonzero(shares)
    vacant = TOP_K - len(held)
    outsiders = np.flatnonzero(np.isfinite(scores) & (shares == 0))
    best = outsiders[np.argsort(-scores[outsiders], kind="stable")[:vacant + DROP]]
    candidates = np.sort(np.r_[held, best])
    ranked = candidates[np.argsort(-scores[candidates], kind="stable")]
    exits = ranked[TOP_K:]
    exits = exits[shares[exits] > 0]
    return exits, best[:vacant + len(exits)]


def replay(dates, stocks, bars, prices, scores, rules):
    if rules.min_commission != 0 or not rules.t_plus_one:
        raise ValueError("Unexpected CUFEL fill rules")
    shares = np.zeros(len(stocks), dtype=np.int64)
    raw_mark = np.zeros(len(stocks))
    adjusted_mark = np.full(len(stocks), np.nan)
    cash = float(CAPITAL)
    daily, orders = [], []
    for i, date in enumerate(dates):
        close, volume, upper, lower = bars[i, :, 3:].T
        known = np.isfinite(close) & (close > 0)
        current = np.where(known, close, adjusted_mark)
        relative = np.divide(current, adjusted_mark, out=np.ones(len(stocks)), where=adjusted_mark > 0)
        raw = prices[i]
        new_mark = np.where(known & np.isfinite(raw) & (raw > 0), raw, raw_mark)
        # Match the published whole-lot account: keep raw shares and settle adjustment value in cash.
        adjustment = np.dot(shares, raw_mark * relative - new_mark)
        cash += adjustment
        raw_mark, adjusted_mark = new_mark, current
        before = cash + shares @ raw_mark
        bought = sold = commission = tax = 0.
        if i:
            exits, entries = plan(scores[i-1], shares)
            for side, candidates in (("sell", exits), ("buy", entries)):
                if side == "buy":
                    # A blocked sale does not free a slot. A blocked buy leaves its ticket in cash.
                    candidates = candidates[:TOP_K - np.count_nonzero(shares)]
                    ticket = cash * RISK_DEGREE / len(candidates) if len(candidates) else 0.
                for col in candidates:
                    price = raw[col]
                    status = "filled"
                    if not known[col] or not volume[col] > 0 or not np.isfinite(volume[col]):
                        status = "no_trade"
                    elif not (np.isfinite(price) and price > 0):
                        raise ValueError(f"Missing execution price on {date} for {stocks[col]}")
                    elif side == "sell" and lower[col] > 0 and close[col] <= lower[col]:
                        status = "lower_limit"
                    elif side == "buy" and upper[col] > 0 and close[col] >= upper[col]:
                        status = "upper_limit"
                    qty = 0
                    if status == "filled":
                        if side == "sell":
                            qty = shares[col]
                        else:
                            qty = int(np.floor(ticket / (price * rules.lot_size) + 1e-12)) * rules.lot_size
                            if not qty:
                                status = "below_one_lot"
                    amount = qty * price if qty else 0.
                    fee = amount * rules.commission_rate
                    stamp = amount * rules.stamp_tax_rate if side == "sell" else 0.
                    commission += fee
                    tax += stamp
                    if side == "sell":
                        sold += amount
                        shares[col] -= qty
                        cash += amount - fee - stamp
                    else:
                        bought += amount
                        shares[col] += qty
                        cash -= amount + fee
                    orders.append((dates[i-1], date, stocks[col], scores[i-1, col], side,
                                   status, qty, price, amount, fee, stamp))
        market_value = shares @ raw_mark
        equity = cash + market_value
        if cash < -1e-6 or np.count_nonzero(shares) > TOP_K or (shares < 0).any():
            raise ArithmeticError(f"Invalid cash or positions on {date}")
        np.testing.assert_allclose(before, equity + commission + tax, atol=1e-7, rtol=0)
        daily.append((date, equity / CAPITAL, equity, cash, market_value, np.count_nonzero(shares),
                      bought, sold, commission, tax, adjustment, (bought + sold) / before,
                      cash / equity, np.dot(shares[~known], raw_mark[~known])))
    nav = pd.DataFrame(daily, columns=["date","nav","equity","cash","stock_value","names","bought","sold",
        "commission","stamp_tax","adjustment_cash","turnover","cash_weight","unquoted_value"])
    orders = pd.DataFrame(orders, columns=["signal_date","date","symbol","score","side","status","shares",
        "raw_close","notional","commission","stamp_tax"])
    held = np.flatnonzero(shares)
    positions = pd.DataFrame({"symbol": stocks[held], "shares": shares[held], "raw_mark": raw_mark[held],
                              "market_value": shares[held] * raw_mark[held]})
    return nav, orders, positions


def audit_orders(nav, orders, positions, rules):
    fills = orders[orders.shares > 0]
    sell = fills.side.eq("sell")
    if (not (fills.shares % rules.lot_size == 0).all() or
            fills.duplicated(["date", "symbol"]).any() or fills.groupby("date").side.apply(
                lambda group: group.eq("sell").sum()).max() > DROP):
        raise ArithmeticError("Whole-lot, T+1 or drop limit violated")
    dates = nav.date.to_list()
    previous = dict(zip(dates[1:], dates[:-1]))
    np.testing.assert_array_equal(orders.date.map(previous), orders.signal_date)
    np.testing.assert_allclose(fills.notional, fills.shares * fills.raw_close)
    np.testing.assert_allclose(fills.commission, fills.notional * rules.commission_rate)
    np.testing.assert_allclose(fills.stamp_tax, fills.notional * sell * rules.stamp_tax_rate)
    signed = np.where(sell, -1, 1)
    flows = fills.assign(movement=-signed * fills.notional - fills.commission - fills.stamp_tax,
                         quantity=signed * fills.shares)
    movement = flows.groupby("date").movement.sum().reindex(dates, fill_value=0).to_numpy()
    np.testing.assert_allclose(CAPITAL + np.cumsum(nav.adjustment_cash + movement), nav.cash, atol=1e-6, rtol=0)
    book = flows.pivot_table(index="date", columns="symbol", values="quantity", aggfunc="sum")
    book = book.reindex(dates).fillna(0).cumsum()
    if (book < 0).any().any():
        raise ArithmeticError("Sale without an existing holding")
    np.testing.assert_array_equal((book > 0).sum(axis=1), nav.names)
    final = positions.set_index("symbol")
    np.testing.assert_array_equal(book.iloc[-1], final.shares.reindex(book.columns, fill_value=0))
    np.testing.assert_allclose(final.market_value.sum() + nav.cash.iloc[-1], nav.equity.iloc[-1])


def summary(nav, daily_ic):
    rows = []
    dates = pd.DatetimeIndex(nav.date)
    for name in ("nav", "five_day", "csi300"):
        values = nav[name].to_numpy()
        for period in ["full", *map(str, dates.year.unique())]:
            loc = np.arange(len(values)) if period == "full" else np.flatnonzero(dates.year == int(period))
            start = values[loc[0]-1] if loc[0] else 1.
            series = np.r_[start, values[loc]]
            ret = series[1:] / series[:-1] - 1
            cr = series[-1] / start - 1
            pred = prediction_summary(*(col.iloc[loc] for col in daily_ic)) if name != "csi300" else {}
            rows.append(dict(portfolio="drop5" if name == "nav" else name, period=period, sessions=len(loc),
                             CR=cr, AR=np.expm1(np.log1p(cr)*252/len(ret)), SR=ret.mean()/ret.std(ddof=1)*np.sqrt(252),
                             MDD=(1-series/np.maximum.accumulate(series)).max(), **pred))
    table = pd.DataFrame(rows)
    for _, group in table.groupby("portfolio", sort=False):
        np.testing.assert_allclose((1 + group.CR.iloc[1:]).prod(), 1 + group.CR.iloc[0])
    return table


def plot(nav):
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    dates = pd.to_datetime(nav.date)
    for key, label, color, style in [
        ("nav", "GRU Top 30 / Drop 5", "#155ca2", "-"),
        ("five_day", "GRU 5-day cohorts", "#b55c0b", "-"),
        ("csi300", "CSI 300 price index", "#397a52", "--"),
    ]:
        ax.plot(dates, nav[key], label=label, color=color, linestyle=style, linewidth=1.55)
    ax.set(ylabel="Net asset value", xlim=(dates.iloc[0], dates.iloc[-1]),
           title="Annual GRU in CSI 300  |  CUFEL fees, 100-share lots")
    ax.legend(loc="upper left", ncol=3)
    ax.grid(axis="y", alpha=.23)
    fig.savefig(OUT / "nav.png", dpi=210)
    fig.savefig(OUT / "nav.pdf", metadata={"CreationDate":None})
    plt.close(fig)


def main(provider):
    rules = FillRules()
    provenance = json.loads((RESULTS / "provenance.json").read_text(encoding="utf-8"))
    inputs = provenance["annual_walk_forward"]["inputs_sha256"]
    for name, expected in inputs.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Input checksum mismatch: {name}")
    for name in ("annual_nav.csv", "annual_daily_ic.csv"):
        if digest(RESULTS / name) != provenance["result_sha256"][name]:
            raise ValueError(f"Reference checksum mismatch: {name}")
    with np.load(CACHE / "full.npz", allow_pickle=False) as archive:
        data = Windows(archive, "csi300")
    with np.load(CACHE / "minute_scoring.npz", allow_pickle=False) as archive:
        minute = Windows(archive, "csi300")
    days = np.flatnonzero(data.dates >= "2024-01-01")
    dates = data.dates[days]
    history = inputs["artifacts/panel.npz"]
    scores, versions = score_years(data, minute, days, {2024:history, 2025:history,
                                  2026:inputs["artifacts/quarterly/full.npz"]})
    ic = daily_correlations(scores, realized_panel(data, days, np.isfinite(scores), 5))
    old_ic = pd.read_csv(RESULTS / "annual_daily_ic.csv")
    np.testing.assert_array_equal(dates, old_ic.date)
    np.testing.assert_allclose(np.column_stack(ic), old_ic[["annual_IC","annual_RankIC"]], atol=2e-9, rtol=0)
    prices = raw_execution_closes(provider, data, days, scores)
    bars = data.bars[days]
    curve, orders, positions = replay(dates, data.stocks, bars, prices, scores, rules)
    audit_orders(curve, orders, positions, rules)
    # Bound the effect of uncertain limit prices on the final day only.
    unknown = json.loads((CACHE / "panel_audit.json").read_text())["last_missing_limits"]
    bars[-1, np.isin(data.stocks, unknown), 5:] = np.nan
    alternative, _, _ = replay(dates, data.stocks, bars, prices, scores, rules)
    np.testing.assert_array_equal(curve.nav.iloc[:-1], alternative.nav.iloc[:-1])
    # Independently re-create the published whole-lot five-day account from these very scores/prices.
    lots = np.full(data.bars.shape[:2], np.nan)
    lots[days] = prices * rules.lot_size / CAPITAL
    baseline, _ = simulate(data.dates, data.stocks, data.bars, scores, 5, days[0], days[-1], TOP_K,
                           fee=rules.commission_rate, sell_fee=rules.commission_rate+rules.stamp_tax_rate,
                           lot_values=lots)
    previous = pd.read_csv(BASE / "gru_lots_nav.csv")
    market = pd.read_csv(RESULTS / "annual_nav.csv")
    for other in (baseline, previous, market):
        np.testing.assert_array_equal(dates, other.date)
    np.testing.assert_allclose(baseline[["nav","cash","fee"]], previous[["nav","cash","fee"]], atol=2e-10, rtol=0)
    curve["five_day"], curve["csi300"] = baseline.nav, market.csi300
    table = summary(curve, ic)
    OUT.mkdir(exist_ok=True)
    for name, frame in [("daily",curve), ("orders",orders), ("end_positions",positions), ("metrics",table)]:
        frame.to_csv(OUT / f"{name}.csv", index=False)
    plot(curve)
    meta = dict(initial_cash=CAPITAL, lot=rules.lot_size, commission=rules.commission_rate,
                sell_stamp=rules.stamp_tax_rate, minimum_commission=rules.min_commission, t_plus_one=rules.t_plus_one,
                topk=TOP_K, drop=DROP, risk_degree=RISK_DEGREE, inputs_sha256=inputs,
                weights_sha256=dict(zip(versions.year.astype(str), versions.weights_sha256)),
                prices_sha256=hashlib.sha256(prices.tobytes()).hexdigest(),
                terminal_relaxed_equity_delta=float(alternative.equity.iloc[-1]-curve.equity.iloc[-1]),
                baseline_sha256=digest(BASE / "gru_lots_nav.csv"))
    (OUT / "execution.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(table.to_string(index=False))
    print(curve.tail(1).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", type=Path, help="Qlib cn_data directory for unadjusted closes")
    main(parser.parse_args().provider)
