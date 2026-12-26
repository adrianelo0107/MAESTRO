"""Daily overlapping Top-K cohorts at the following close. Positions use adjusted-value units."""
import numpy as np
import pandas as pd


def select_top(scores, top_k):
    eligible = np.flatnonzero(np.isfinite(scores))
    # Stock columns are sorted by six-digit code, providing a stable tie break.
    return eligible[np.argsort(-scores[eligible], kind="stable")[:top_k]]


def whole_lot_value(change, lot_values):
    values = np.divide(np.abs(change),lot_values,out=np.zeros_like(change),where=lot_values>0)
    filled = np.floor(values+1e-10)*np.nan_to_num(lot_values,nan=0.)
    return np.sign(change)*filled


def invest_sleeve(old, cash, picks, buy, sell, top_k, fee, sell_fee=None, lot_values=None):
    """Find affordable equal post-fee tickets; retain frozen names and cash for failed buys."""
    chosen = np.zeros(len(old), bool)
    chosen[picks] = True
    target = np.zeros_like(old)
    target[~sell] = old[~sell]
    if lot_values is not None:
        exits = ~chosen & sell
        target[exits] = np.maximum(0.,old[exits]-whole_lot_value(old[exits],lot_values[exits]))
    equity = old.sum() + cash
    # Untouched blocked exits are not available to finance this new batch.
    available = equity - target[~chosen].sum()
    current = old[picks]
    min_holding = np.where(sell[picks], 0., current)
    max_holding = np.where(buy[picks], np.inf, current)
    outside_sales = (old[~chosen] - target[~chosen]).sum()
    sell_fee = fee if sell_fee is None else sell_fee

    def fees_for(change):
        if fee == sell_fee:
            return fee * np.abs(change).sum()
        return fee * np.maximum(change, 0).sum() + sell_fee * np.maximum(-change, 0).sum()

    def holdings_at(ticket):
        selected = np.clip(ticket, min_holding, max_holding)
        if lot_values is not None:
            selected = np.maximum(0.,current+whole_lot_value(selected-current,lot_values[picks]))
        return selected

    def bill(ticket):
        selected = holdings_at(ticket)
        fees = (fee * (outside_sales + np.abs(selected-current).sum()) if fee == sell_fee
                else sell_fee * outside_sales + fees_for(selected-current))
        # Keep unfilled tickets in cash rather than increasing successful orders.
        return (top_k-len(picks))*ticket + np.maximum(selected, ticket).sum() + fees

    low, high = 0., max(available/top_k, 0.)
    for _ in range(42):
        mid = (low + high)/2
        if bill(mid) <= available:
            low = mid
        else:
            high = mid
    target[picks] = holdings_at(low)
    turnover = np.abs(target-old).sum()
    paid = fee * turnover if fee == sell_fee else fees_for(target-old)
    balance = equity-target.sum()-paid
    if balance < -1e-9 * max(equity, 1):
        raise ArithmeticError("Negative cash after fees")
    blocked_buys = int(np.count_nonzero((current + 1e-11 < low) & ~buy[picks]))
    pending = ~chosen & ((target > 1e-12) if lot_values is not None else (~sell & (old > 0)))
    return target, max(0.,balance), turnover, paid, pending, blocked_buys


def simulate(dates, stocks, bars, scores, horizon, begin, end, top_k=30, fee=.0005,
             *, fill_at_upper_limit=False, sell_fee=None, lot_values=None):
    """Use only t scores to trade at t+1. Open only cohorts that can mature inside the test."""
    n = len(stocks)
    sell_fee = fee if sell_fee is None else sell_fee
    cash = np.full(horizon, 1./horizon)
    book = np.zeros((horizon,n), dtype=float)
    pending = np.zeros_like(book, dtype=bool)
    marks = np.full(n, np.nan)
    previous_lots = np.zeros(n) if lot_values is not None else None
    records, orders = [], []
    for day in range(begin, end+1):
        hi, op, lo, close, vol, up, down = bars[day].T
        known = np.isfinite(close) & (close>0)
        marked = np.where(known, close, marks)
        rel = np.divide(marked, marks, out=np.ones(n), where=np.isfinite(marks)&np.isfinite(marked))
        lots = None if lot_values is None else lot_values[day]
        if lots is None:
            book *= rel
        else:
            # Preserve raw share counts while settling the wealth effect of
            # adjusted prices (e.g. dividend cash) outside of trade orders.
            current_lots = np.where(known & (lots>0),lots,previous_lots)
            counts = np.divide(book,previous_lots,out=np.zeros_like(book),where=previous_lots>0)
            np.testing.assert_allclose(counts,np.rint(counts),rtol=0,atol=1e-8)
            marked_book = np.rint(counts)*current_lots
            cash += (book*rel-marked_book).sum(axis=1)
            book = marked_book
            previous_lots = current_lots
        marks = marked
        tradable = known & np.isfinite(vol) & (vol>0)
        buy = tradable & (~np.isfinite(up) | (up<=0) | (close<up))
        if fill_at_upper_limit:
            buy |= tradable & (close == up)
        sell = tradable & (~np.isfinite(down) | (down<=0) | (close>down))
        start_equity = book.sum()+cash.sum()
        volume, fees, blocked_buys = 0., 0., 0
        if day > begin:
            # Each sleeve has its own cash; an overdue blocked exit is retried daily.
            slot = (day-begin-1)%horizon
            retry = pending & sell
            retry[slot] = False
            sale = np.where(retry, book, 0.)
            if lots is not None:
                sale = whole_lot_value(sale,lots)
            sold = sale.sum(axis=1)
            volume += sold.sum()
            fees += sold.sum()*sell_fee
            cash += sold*(1-sell_fee)
            if lots is None:
                book[retry] = 0.
                pending[retry] = False
            else:
                book = np.maximum(0.,book-sale)
                pending[retry] = book[retry]>1e-12
            opening = day+horizon <= end
            picks = select_top(scores[day-1-begin], top_k) if opening else np.array([],int)
            old = book[slot].copy()
            new, cash[slot], traded, paid, pending[slot], blocked_buys = invest_sleeve(
                old, cash[slot], picks, buy, sell, top_k, fee, sell_fee, lots)
            book[slot] = new
            volume += traded
            fees += paid
            if opening:
                orders.append(dict(signal=dates[day-1],entry=dates[day],scheduled_exit=dates[day+horizon],
                                   sleeve=slot,stocks=",".join(stocks[picks]),buy_blocked=blocked_buys))
        equity = book.sum()+cash.sum()
        if not np.isclose(equity+fees, start_equity, atol=1e-10,rtol=1e-10):
            raise ArithmeticError("Self-financing balance failed")
        records.append(dict(date=dates[day],nav=equity,cash=cash.sum(),names=(book.sum(0)>1e-12).sum(),
                            turnover=volume/start_equity,fee=fees,blocked_buys=blocked_buys,
                            overdue_value=book[pending].sum(),unquoted_value=book[:,~known].sum()))
    return pd.DataFrame(records), pd.DataFrame(orders)


def performance(curve, annual_days=252):
    nav = curve.nav.to_numpy()
    ret = nav[1:]/nav[:-1]-1
    sd = ret.std(ddof=1)
    return dict(AR=(nav[-1]/nav[0])**(annual_days/len(ret))-1, CR=nav[-1]/nav[0]-1,
                SR=ret.mean()/sd*np.sqrt(annual_days) if sd>0 else None,
                MDD=float((1-nav/np.maximum.accumulate(nav)).max()), days=len(ret),
                average_daily_turnover=float(curve.turnover.iloc[1:].mean()), total_fees=curve.fee.sum(),
                final_locked_weight=curve.overdue_value.iloc[-1]/nav[-1],
                CR_if_final_locked_written_off=(nav[-1]-curve.overdue_value.iloc[-1])/nav[0]-1,
                max_overdue_weight=float((curve.overdue_value/curve.nav).max()),
                peak_names=int(curve.names.max()), blocked_buys=int(curve.blocked_buys.sum()))

