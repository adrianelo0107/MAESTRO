"""Extract the original Qlib Alpha158 fields once and keep raw values for annual scaling."""
import argparse
import json

import numpy as np
import pandas as pd

from experiment import END, FEATURES, PROVIDER, ROOT, digest, intervals, membership, save_json


def prepare(provider, dest, start_date="2017-10-10"):
    import qlib
    from qlib.constant import REG_CN
    from qlib.contrib.data.loader import Alpha158DL
    from qlib.data import D

    dest.mkdir(parents=True, exist_ok=True)
    inputs = {str(path.relative_to(provider)): digest(path) for path in
              [provider/"instruments/all.txt", provider/"instruments/csi300.txt", provider/"calendars/day.txt"]}
    marker = dest / "manifest.json"
    if marker.exists():
        previous = json.loads(marker.read_text())
        if (previous["source"] != str(provider.resolve()) or previous["provider_sha256"] != inputs
                or previous["features"] != FEATURES or previous["last"] != END or previous["first"] != start_date
                or any(digest(dest/name) != value for name, value in previous["files"].items())):
            raise ValueError("Stored FactorVAE panel differs from its manifest")
        return
    qlib.init(provider_uri=str(provider.resolve()), region=REG_CN, kernels=6,
              expression_cache=None, dataset_cache=None)
    calendar = np.array(D.calendar(start_time=start_date, end_time=END), dtype="datetime64[D]")
    dates = pd.DatetimeIndex(calendar)
    all_a = intervals(provider, "all")
    all_a = all_a[all_a.ticker.str.fullmatch(r"SH(?:60[0135]|68[89])\d{3}|SZ(?:00[0123]|30[012])\d{3}")]
    all_a = all_a[(all_a.start <= END) & (all_a.end >= str(calendar[0]))]
    tickers = np.array(sorted(all_a.ticker.unique()))
    member = membership(all_a, tickers, calendar)
    csi300 = membership(intervals(provider, "csi300"), tickers, calendar)
    if str(calendar[-1]) != END or not (csi300.sum(axis=0)[dates.year >= 2024] == 300).all():
        raise ValueError("Incomplete calendar or historical CSI 300 membership")
    expr, names = Alpha158DL.get_feature_config()
    lookup = dict(zip(names, expr))
    fields = [lookup[n] for n in FEATURES] + ["$close", "$volume"]
    shape = (len(tickers),len(calendar))
    raw = np.lib.format.open_memmap(dest/"raw.npy", mode="w+", dtype="f4", shape=(*shape,len(FEATURES)))
    close = np.full(shape,np.nan,dtype="f4")
    trade = np.zeros(shape,dtype=bool)
    for start in range(0,len(tickers),96):
        batch = tickers[start:start+96].tolist()
        index = pd.MultiIndex.from_product([batch,dates],names=["instrument","datetime"])
        frame = D.features(batch,fields,start_time=str(calendar[0]),end_time=END,freq="day").reindex(index)
        values = frame.to_numpy(dtype="f4").reshape(len(batch),len(calendar),len(fields))
        part = slice(start,start+len(batch))
        raw[part] = values[:,:,:-2]
        close[part] = values[:,:,-2]
        volume = values[:,:,-1]
        trade[part] = member[part] & np.isfinite(close[part]) & (close[part]>0) & np.isfinite(volume) & (volume>0)
        if start % 480 == 0:
            print("Features extracted", start+len(batch), "/", len(tickers), flush=True)
    raw.flush()
    eligible = np.zeros_like(trade)
    cumulative = np.pad(trade.cumsum(1,dtype="i4"),((0,0),(1,0)))
    eligible[:,19:] = cumulative[:,20:]-cumulative[:,:-20]==20
    label = np.full_like(close,np.nan)
    np.divide(close[:,2:],close[:,1:-1],out=label[:,:-2],where=trade[:,2:]&trade[:,1:-1])
    label[:,:-2] -= 1
    for name, values in dict(calendar=calendar,tickers=tickers,trade=trade,eligible=eligible,label=label,csi300=csi300).items():
        np.save(dest/(name+".npy"),values)
    archive_manifest = provider.parents[1] / "source_manifest.json"
    archive_hash = json.loads(archive_manifest.read_text()).get("archive_sha256") if archive_manifest.is_file() else None
    save_json(marker,dict(source=str(provider.resolve()), qlib=qlib.__version__,
                          provider_sha256=inputs, release_sha256=archive_hash,
                          first=str(calendar[0]), last=END, features=FEATURES, expressions=fields,
                          tickers=len(tickers), sessions=len(calendar),
                          files={path.name:digest(path) for path in sorted(dest.glob("*.npy"))}))
    print("Annual FactorVAE features ready", shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider",type=type(PROVIDER),default=PROVIDER)
    args = parser.parse_args()
    prepare(args.provider, ROOT/"artifacts/panel")
