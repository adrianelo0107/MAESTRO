"""Add course-wide price limits to the previously verified daily execution calendar."""
from datetime import date
import sys

import numpy as np
import pandas as pd

from experiment import ROOT, digest, save_json

CACHE = ROOT/"artifacts/all_a"
GRU = ROOT.parent/"cross_sectional_gru/artifacts/quarterly"
START, END = "2024-11-13", "2026-11-12"


def course_limits(dates):
    sys.path.insert(0,str(ROOT.parents[1]/"research"))
    from download_minutes import DataClientError, cached_query

    def batch(sessions):
        begin,end = sessions[0],sessions[-1]
        try:
            return cached_query(CACHE/f"limits_{begin}_{end}.parquet","market.stock.daily_limits",
                                ("symbol","trading_date","up_limit","down_limit"),
                                date.fromisoformat(begin),date.fromisoformat(end))
        except DataClientError as exc:
            if exc.error_info.code!="DATA_RESULT_TOO_LARGE" or len(sessions)<2:
                raise
            mid = len(sessions)//2
            return pd.concat([batch(sessions[:mid]),batch(sessions[mid:])],ignore_index=True)

    months = sorted({d[:7] for d in dates})
    result = pd.concat([batch(dates[np.char.startswith(dates,m)]) for m in months],ignore_index=True)
    result["date"] = result.trading_date.astype(str)
    return result.set_index(["date","symbol"],verify_integrity=True)[["up_limit","down_limit"]]


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    panel = GRU/"full.npz"
    with np.load(panel,allow_pickle=False) as data:
        d = data["dates"]
        dates = d[(d>=START)&(d<=END)]
        stocks = data["stocks"]
        bars = data["bars"][(d>=START)&(d<=END)]
    assert len(dates)==485 and dates[0]==START and dates[-1]==END
    traded = np.isfinite(bars[:,:,3]) & (bars[:,:,3]>0) & (bars[:,:,4]>0)
    high,_,low,close,_,upper,lower = bars.transpose(2,0,1)
    official = np.isfinite(upper) & (upper>0) & np.isfinite(lower) & (lower>0)
    early = dates<"2026-01-01"
    buy = ~traded | (official & (close>=upper)) | (traded & ~official & (close>=high))
    sell = ~traded | (official & (close<=lower)) | (traded & ~official & (close<=low))
    uncertain = traded & ~official
    recent = dates[~early]
    quotes = pd.concat([pd.read_parquet(GRU/"daily"/f"{day}.parquet") for day in recent],
                       keys=recent,names=["date","symbol"],verify_integrity=True)
    index = pd.MultiIndex.from_product([recent,stocks],names=["date","symbol"])
    h,l,c = quotes[["high","low","close"]].reindex(index).to_numpy().reshape(len(recent),len(stocks),3).transpose(2,0,1)
    up,down = course_limits(recent).reindex(index).to_numpy(dtype=float).reshape(len(recent),len(stocks),2).transpose(2,0,1)
    active = traded[~early]
    if not (np.isfinite(c)&np.isfinite(l)&np.isfinite(h))[active].all():
        raise ValueError("Missing raw prices on an observed trade date")
    has = np.isfinite(up)&np.isfinite(down)&(up>0)&(down>0)&(up>=down)
    # The inputs are unadjusted prices. Cent rounding makes equal-price tests stable.
    c,h,l,up,down = (np.round(x,2) for x in (c,h,l,up,down))
    buy[~early] = ~active | (has & (c>=up)) | (active & ~has & (c>=h))
    sell[~early] = ~active | (has & (c<=down)) | (active & ~has & (c<=l))
    uncertain[~early] = active & ~has
    official[~early] = has
    filename = CACHE/"execution_flags.npz"
    np.savez_compressed(filename,dates=dates,stocks=stocks,limit_buy=buy,limit_sell=sell,uncertain=uncertain)
    stats = []
    for year in ("2024","2025","2026"):
        k = np.char.startswith(dates,year)
        stats.append(dict(year=year,observed=int(traded[k].sum()),with_limits=int((traded[k]&official[k]).sum()),
                          missing=int(uncertain[k].sum()),missing_before_cutoff=int(uncertain[k & (dates!=END)].sum())))
    save_json(CACHE/"execution_audit.json",dict(start=START,end=END,stocks=len(stocks),dates=len(dates),coverage=stats,
              source_premarket="existing RiceQuant-derived historical execution panel through 2025",
              source_recent="CUFEL market.stock.daily_limits and daily bars from course minutes",
              raw_limits_sha256={file.name:digest(file) for file in sorted(CACHE.glob("limits_*.parquet"))},
              base_panel_sha256=digest(panel),flags_sha256=digest(filename)))
    print(stats,flush=True)


if __name__=="__main__":
    main()
