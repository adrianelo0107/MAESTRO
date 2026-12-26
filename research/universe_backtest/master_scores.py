"""Run the five frozen MASTER networks on each daily cross-section, using historical Qlib membership."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def members(path, dates, codes):
    frame = pd.read_csv(path, sep="\t", names=["ticker","first","last"])
    aligned = np.zeros((len(dates),len(codes)),bool)
    lookup = {s:i for i,s in enumerate(codes)}
    for ticker,start,end in frame.itertuples(index=False):
        if ticker in lookup:
            aligned[dates.searchsorted(pd.Timestamp(start)):dates.searchsorted(pd.Timestamp(end),side="right"),lookup[ticker]] = True
    return aligned


def run(provider, model_dir, output, pools=("all_a","csi1000"), feature_cache=None):
    import torch
    import qlib
    from qlib.data import D
    from qlib.contrib.data.loader import Alpha158DL
    sys.path.insert(0,str(model_dir))
    from master import MASTER
    from infer import normalize

    qlib.init(provider_uri=str(provider),region="cn",kernels=6,expression_cache=None,dataset_cache=None)
    dates = pd.DatetimeIndex(D.calendar(start_time="2023-12-15",end_time="2026-11-11"))
    intervals = pd.read_csv(provider/"instruments/all.txt",sep="\t",names=["ticker","start","end"])
    valid = intervals.ticker.str.fullmatch(r"SH6[0-9]{5}|SZ(?:00|30)[0-9]{4}")
    codes = sorted(intervals.loc[valid & (intervals.start<="2026-11-11") & (intervals.end>="2023-12-15"),"ticker"].unique())
    mask = members(provider/"instruments/all.txt",dates,codes)
    universes = {pool: mask if pool == "all_a" else
                 members(provider/"instruments"/f"{pool}.txt",dates,codes) for pool in pools}
    stock_scale = pd.read_csv(model_dir/"artifacts/stock158_scaler.csv",index_col=0)
    market_scale = pd.read_csv(model_dir/"artifacts/market63_scaler.csv",index_col=0)
    expr,names = Alpha158DL.get_feature_config()
    assert list(names)==list(stock_scale.index)
    output.mkdir(parents=True,exist_ok=True)
    shape=(len(dates),len(codes),len(names))
    if feature_cache is None:
        cube = np.lib.format.open_memmap(output/"features.npy",mode="w+",dtype="f4",shape=shape)
    else:
        cube = np.load(feature_cache,mmap_mode="r")
        if cube.shape!=shape or cube.dtype!=np.float32:
            raise ValueError("Feature cache does not match the historical date and stock grid")
    tradable = np.zeros(mask.shape,bool)
    for pos in range(0,len(codes),96):
        batch=codes[pos:pos+96]
        if feature_cache is not None and not any(u[:,pos:pos+len(batch)].any() for u in universes.values()):
            continue
        fields = [*expr,"$close","$volume"] if feature_cache is None else ["$close","$volume"]
        frame=D.features(batch,fields,start_time=dates[0],end_time=dates[-1],freq="day")
        frame=frame.reindex(pd.MultiIndex.from_product([batch,dates],names=["instrument","datetime"]))
        values=frame.to_numpy(dtype="f4").reshape(len(batch),len(dates),-1).transpose(1,0,2)
        if feature_cache is None:
            cube[:,pos:pos+len(batch)] = normalize(values[:,:,:-2],stock_scale["median"].to_numpy(),stock_scale["scale"].to_numpy())
        tradable[:,pos:pos+len(batch)] = (values[:,:,-2]>0) & (values[:,:,-1]>0)
        print("Alpha158",pos+len(batch),len(codes),flush=True)
    if feature_cache is None:
        cube.flush()
    ix=["SH000300","SH000905","SH000906"]
    data=D.features(ix,["$close","$amount"],start_time="2023-08-01",end_time=dates[-1])
    columns={}
    for s in ix:
        prices=data.loc[s].sort_index()
        ret=prices["$close"].pct_change(fill_method=None)
        amount=prices["$amount"].replace(0,np.nan)
        columns[s+"_RET"]=ret
        for n in (5,10,20,30,60):
            r=ret.rolling(n,min_periods=1); a=amount.rolling(n,min_periods=1)
            for k,v in [("RET_MEAN",r.mean()),("RET_STD",r.std()),("AMT_MEAN",a.mean()/amount),("AMT_STD",a.std()/amount)]:
                columns[f"{s}_{k}{n}"]=v
    market=pd.DataFrame(columns).reindex(dates)
    assert list(market)==list(market_scale.index) and market.notna().all().all()
    market=normalize(market.to_numpy(),market_scale["median"].to_numpy(),market_scale["scale"].to_numpy())
    models=[]
    for seed in range(5):
        model=MASTER(158,256,4,2,.5,.5,158,221,5)
        model.load_state_dict(torch.load(model_dir/f"artifacts/master_seed_{seed}.pt",map_location="cpu",weights_only=True))
        models.append(model.to("cuda").eval())
    results=[]
    with torch.inference_mode():
        for i,d in enumerate(dates):
            if d<pd.Timestamp("2023-12-29"):
                continue
            base=mask[i-7:i+1].all(axis=0) & tradable[i]
            for pool,universe in universes.items():
                ids=np.flatnonzero(base & universe[i])
                assert len(ids)>=30
                stocks=np.asarray(cube[i-7:i+1,ids]).transpose(1,0,2)
                x=np.concatenate([stocks,np.broadcast_to(market[i-7:i+1],(len(ids),8,63))],axis=2)
                inp=torch.from_numpy(x).cuda()
                pred=np.stack([m(inp).cpu().numpy() for m in models])
                assert np.isfinite(pred).all()
                score=pd.DataFrame(pred.T).rank(pct=True).mean(axis=1).to_numpy()
                top=np.argsort(-score,kind="stable")[:30]
                results.append(dict(date=str(d.date()),pool=pool,eligible=len(ids),
                                    stocks=",".join(codes[ids[j]][2:] for j in top)))
            if len(results)%40==0:
                print("Scored",d.date(),flush=True)
    pd.DataFrame(results).to_csv(output/"master.csv",index=False)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("provider","model_dir","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--pools",nargs="+",choices=("all_a","csi1000","csi300"),default=("all_a","csi1000"))
    cli.add_argument("--feature-cache",type=Path,help="Alpha158 cube produced with the same provider, dates and stock axis")
    args=cli.parse_args()
    run(args.provider,args.model_dir.resolve(),args.output,args.pools,args.feature_cache)
