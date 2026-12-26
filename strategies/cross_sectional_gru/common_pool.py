"""Compare all three fitted models on identical signal-date CSI300 candidates and execution."""
import json

import numpy as np
import pandas as pd

from windows import CFG, ROOT, Windows
from portfolio import simulate, performance
from signal_metrics import cross_sectional_summary, realized_panel


def compare():
    out=ROOT/"outputs/backtest"
    models=ROOT/"outputs/models"
    with np.load(ROOT/"artifacts/panel.npz") as f:
        data=Windows(f,"csi300")
    days=data.split("test")
    pools=("all_a","csi300","csi800")
    matrices={}
    allowed=data.eligible[days].copy()
    for pool in pools:
        path=models/pool
        if not json.loads((path/"scoring.json").read_text())["fp32"]:
            raise ValueError("Use full-precision exports")
        frame=pd.read_parquet(path/"scores.parquet",filters=[("symbol","in",data.stocks.tolist())])
        frame=frame.set_index(["date","symbol"],verify_integrity=True)
        matrices[pool]={h:frame[f"score_{h}"].unstack().reindex(index=data.dates[days],columns=data.stocks).to_numpy()
                        for h in CFG["horizons"]}
        for score in matrices[pool].values():
            allowed &= np.isfinite(score)
    rows=[]
    for h in CFG["horizons"]:
        realized = realized_panel(data, days, allowed, h)
        for pool in pools:
            pred=np.where(allowed,matrices[pool][h],np.nan)
            signal = cross_sectional_summary(pred, realized)
            curve,_=simulate(data.dates,data.stocks,data.bars,pred,h,days[0],days[-1],CFG["top_k"],CFG["one_way_fee"])
            rows.append(dict(trained_on=pool,horizon=h,**signal,**performance(curve,CFG["annual_days"])))
    result=pd.DataFrame(rows)
    result.to_csv(out/"common_csi300.csv",index=False)
    print("Daily common candidates",int(allowed.sum(1).min()),int(allowed.sum(1).max()),
          "excluded relative to CSI300 eligible",int((data.eligible[days]&~allowed).sum()))
    print(result.loc[result.horizon==5,["trained_on","IC","RankIC","AR","CR","SR","MDD"]].to_string(index=False))


if __name__=="__main__":
    compare()

