"""Reconstruct every daily equity from signed orders and price returns independently."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from execution import BUY_FEE, CASH, SELL_FEE
from policy import Panel


def audit(panel, directory):
    accounts = pd.read_csv(directory/"daily_accounts.csv")
    symbols = pd.Index(panel.stocks)
    calendar = pd.Index(panel.dates)
    rows = []
    for strategy, ledger in accounts.groupby("strategy",sort=False):
        orders = pd.read_csv(directory/f"orders_{strategy}.csv",dtype={"stock":str})
        quantities = np.zeros(len(symbols),int)
        equity = CASH
        pnl_long = pnl_short = total_fees = 0.
        max_error = 0.
        if len(orders):
            assert orders.groupby("stock").group.nunique().max()==1
        batches = dict(tuple(orders.groupby("date")))
        for row in ledger.itertuples(index=False):
            d = calendar.get_loc(row.date)
            previous_value = quantities*np.nan_to_num(panel.raw[d-1].astype(float))
            movement = panel.rel[d].astype(float)-1.
            gain = np.maximum(previous_value,0)@movement
            hedge = np.minimum(previous_value,0)@movement
            pnl_long += gain
            pnl_short += hedge
            fee = 0.
            if row.date in batches:
                fills = batches[row.date]
                j = symbols.get_indexer(fills.stock)
                change = fills.shares.to_numpy()
                assert (change % 100==0).all() and len(set(j))==len(j)
                if strategy!="ls":
                    assert (quantities[j]+change>=0).all()
                assert np.where(change>0,panel.buy[d,j],panel.sell[d,j]).all()
                fee = (abs(change)*panel.raw[d,j].astype(float)*np.where(change>0,BUY_FEE,SELL_FEE)).sum()
                quantities[j] += change
            total_fees += fee
            equity += gain+hedge-fee
            max_error = max(max_error,abs(equity-CASH*row.nav))
            np.testing.assert_allclose(equity,CASH*row.nav,atol=.005,rtol=0)
            np.testing.assert_allclose(fee,row.fee,atol=.00001)
        rows.append(dict(strategy=strategy,long_gross_cny=pnl_long,short_gross_cny=pnl_short,
                         paid_cny=total_fees,profit_cny=equity-CASH,max_nav_error_cny=max_error,
                         terminal_stocks=int(np.count_nonzero(quantities)),fills=len(orders)))
    (directory/"audit.json").write_text(json.dumps(rows,indent=2))
    print(directory, "independent daily reconstruction OK",max(r["max_nav_error_cny"] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directories",type=Path,nargs="+")
    p.add_argument("--cache",type=Path,default=Path("cache"))
    args=p.parse_args()
    panel=Panel(args.cache)
    for directory in args.directories:
        audit(panel,directory)
