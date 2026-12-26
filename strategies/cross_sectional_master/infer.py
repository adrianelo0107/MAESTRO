"""Replay frozen five-model MASTER from one day's complete cross-sectional feature batch."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from master import MASTER
ROOT=Path(__file__).resolve().parent

def scaler(name):
    s=pd.read_csv(ROOT/"artifacts"/f"{name}_scaler.csv",index_col=0)
    return s.index.to_numpy(str),s["median"].to_numpy(),s["scale"].to_numpy()

def normalize(x,median,scale):
    x=np.where(np.isfinite(x),x,np.nan)
    z=np.clip((x-median)/scale,-3,3)
    return np.nan_to_num(z,nan=0).astype(np.float32)

def predict_batch(path,device="cpu"):
    with np.load(path,allow_pickle=False) as f:
        stock=f["stock"]; market=f["market"]; tickers=f["tickers"].astype(str)
        stock_cols=f["stock_columns"].astype(str);market_cols=f["market_columns"].astype(str)
        day=str(f["date"].item())
    if stock.shape!=(len(tickers),8,158) or market.shape!=(8,63):
        raise ValueError("Expected stock (N,8,158), market (8,63)")
    if len(tickers)<30 or len(set(tickers))!=len(tickers):
        raise ValueError("Need at least 30 unique eligible tickers in full daily cross-section")
    sc,sm,ss=scaler("stock158");mc,mm,ms=scaler("market63")
    if not np.array_equal(stock_cols,sc) or not np.array_equal(market_cols,mc):
        raise ValueError("Feature columns/order must match training scalers exactly")
    x=np.concatenate([normalize(stock,sm,ss),np.broadcast_to(normalize(market,mm,ms)[None,:,:],(len(tickers),8,63))],axis=-1)
    xt=torch.from_numpy(x).to(device);scores=[]
    for seed in range(5):
        model=MASTER(d_feat=158,d_model=256,t_nhead=4,s_nhead=2,T_dropout_rate=.5,S_dropout_rate=.5,
                     gate_input_start_index=158,gate_input_end_index=221,beta=5).to(device)
        model.load_state_dict(torch.load(ROOT/"artifacts"/f"master_seed_{seed}.pt",map_location="cpu",weights_only=True))
        model.eval()
        with torch.inference_mode():
            score=model(xt).reshape(-1).cpu().numpy()
        scores.append(pd.Series(score).rank(pct=True).to_numpy())
    ensemble=np.mean(scores,axis=0)
    return pd.DataFrame({"date":day,"ticker":tickers,"score":ensemble}).sort_values(["score","ticker"],ascending=[False,True])

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("batch");p.add_argument("--output",default="master_signals.csv");p.add_argument("--device",default="cpu")
    a=p.parse_args(); predict_batch(a.batch,a.device).to_csv(a.output,index=False)
