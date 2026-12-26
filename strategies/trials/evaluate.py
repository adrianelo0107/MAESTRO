"""Replay the six selected annual checkpoints and audit trades against the source tape."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from execution import BUY_FEE, CASH, SELL_FEE
from policy import Panel, Trials
from prepare import digest
from replay import run


def main(cache, models, out):
    panel = Panel(cache)
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    source = json.loads((cache/"source.json").read_text())
    checkpoints,selection = {},[]
    for mode in ("ls","long"):
        checkpoints[mode] = {}
        for year in (2024,2025,2026):
            directory = models/str(year)/mode
            complete = json.loads((directory/"complete.json").read_text())
            history = json.loads((directory/"validation.json").read_text())
            chosen = max(history,key=lambda x:x["SR"])
            state = torch.load(directory/"best.pt",map_location="cpu")
            assert state["step"]==chosen["step"] and history[-1]["step"]==complete["updates"]
            assert state["info"]["source"]==source and state["info"]["train_last"]<chosen["first"]
            assert chosen["last"]<f"{year}-01-01"
            net = Trials()
            net.load_state_dict(state["model"])
            checkpoints[mode][year] = net.eval()
            selection.append(dict(year=year,objective=mode,step=chosen["step"],validation_SR=chosen["SR"],
                                  train_first=complete["train_first"],train_last=complete["train_last"],
                                  valid_first=chosen["first"],valid_last=chosen["last"],sha256=digest(directory/"best.pt")))
    pd.DataFrame(selection).to_csv(out/"checkpoints.csv",index=False)
    fixed,reference = None,None
    accounts = []
    for label,mode,parent in [("ls","ls","ls"),("same_half","half",None),
                              ("same_full","long",None),("retrained","long","long")]:
        free = parent is not None
        curve,decisions,orders,signals = run(panel,"2024-01-02","2026-11-12",
                 checkpoints[parent] if free else {},mode,fixed=None if free else fixed,record=True)
        if label=="ls":
            fixed,reference = decisions,signals
        if not free:
            pd.testing.assert_frame_equal(reference,signals)
        assert (curve.nav>0).all() and curve.nav.iat[0]==1.
        if mode!="ls":
            assert (curve.short_value==0).all()
        if len(orders):
            assert (orders.shares%100==0).all() and not orders.duplicated(["date","stock"]).any()
            d = pd.Index(panel.dates).get_indexer(orders.date)
            j = pd.Index(panel.stocks).get_indexer(orders.stock)
            assert (np.minimum(d,j)>=0).all()
            assert np.where(orders.shares>0,panel.buy[d,j],panel.sell[d,j]).all()
            np.testing.assert_allclose(orders.price,panel.raw[d,j])
            value = orders.shares*orders.price
            paid = value.abs()*np.where(value>0,BUY_FEE,SELL_FEE)
            np.testing.assert_allclose(paid.sum(),curve.fee.sum())
            assert ((orders.date>curve.date.iloc[0])&(orders.date<=curve.date.iloc[-1])).all()
        np.testing.assert_allclose(curve.nav*CASH,curve.cash+curve.long_value-curve.short_value,atol=1e-5)
        orders.to_csv(out/f"orders_{label}.csv",index=False)
        if free:
            signals.to_csv(out/f"signals_{label}.csv",index=False)
        accounts.append(curve.assign(strategy=label))
        print(label,curve.nav.iat[-1],len(orders),curve.fee.sum(),flush=True)
    pd.concat(accounts,ignore_index=True).to_csv(out/"daily_accounts.csv",index=False)
    (out/"source.json").write_text(json.dumps(source,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--models",type=Path,default=Path("models"))
    p.add_argument("--out",type=Path,default=Path("results"))
    main(**vars(p.parse_args()))
