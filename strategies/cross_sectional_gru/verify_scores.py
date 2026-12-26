"""Compare CUDA score exports against deployable NumPy inference on the first and last test days."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from inference import predict_windows
from windows import CFG, ROOT, Windows


def verify(pool):
    directory=ROOT/"outputs/models"/pool
    export=dict(np.load(directory/"inference.npz"))
    with np.load(ROOT/"artifacts/panel.npz") as archive:
        data=Windows(archive,pool)
    days=data.split("test")[[0,-1]]
    errors=[]
    for d in days:
        datestr=data.dates[d]
        recorded=pd.read_parquet(directory/"scores.parquet",filters=[("date","=",str(datestr))]).set_index("symbol")
        # Use a code-spaced subsample of eligible and ineligible members for fast CPU checking.
        subset=np.unique(np.r_[np.flatnonzero(data.eligible[d])[::13],np.flatnonzero(~data.eligible[d])[::17]])
        values=data.x[d-CFG["lookback"]+1:d+1,subset].transpose(1,0,2)
        keep,pred=predict_windows(values,export)
        members=keep & data.eligible[d,subset]
        if not np.all(keep[data.eligible[d,subset]]):
            raise ValueError("An eligible GPU sample was dropped by the CPU port")
        expected=recorded.loc[data.stocks[subset[members]], [f"score_{h}" for h in CFG["horizons"]]].to_numpy()
        scores=pred[data.eligible[d,subset][keep]]
        error=float(np.abs(expected-scores).max())
        np.testing.assert_allclose(scores,expected,rtol=2e-4,atol=2e-5)
        errors.append(dict(date=datestr,stocks=len(scores),max_abs_error=error))
    print(pool,json.dumps(errors))
    return errors


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("pools",nargs="*",default=["csi300","csi800","all_a"])
    for pool in p.parse_args().pools:
        verify(pool)

