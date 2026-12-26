"""Fetch index-provider daily closes and compare their overlap with local Qlib."""
import argparse
import pandas as pd
import requests
from daily_inputs import OUTPUT,END


def fetch(csi300=False):
    local=pd.read_csv(OUTPUT/"indices.csv",index_col="date").loc["2023-12-29":END]
    out=pd.DataFrame(index=local.index)
    for code in (["000300"] if csi300 else ["000985","000852"]):
        r=requests.get("https://www.csindex.com.cn/csindex-home/perf/index-perf",
                       params=dict(indexCode=code,startDate="20231229",endDate=END.replace("-","")),
                       timeout=45,headers={"Referer":"https://www.csindex.com.cn/","User-Agent":"Mozilla/5.0"})
        r.raise_for_status()
        frame=pd.DataFrame(r.json()["data"]); assert set(frame.indexCode)=={code}
        frame.index=pd.to_datetime(frame.tradeDate,format="%Y%m%d").dt.strftime("%Y-%m-%d")
        assert frame.index.is_unique and set(local.index)==set(frame.index)
        close=out[code]=frame.close.astype(float).reindex(out.index)
        overlap=(local["SH"+code]/close-1).abs().dropna()
        assert len(overlap)>300 and overlap.median()<.0001
        print(code,"matched days",len(overlap),"max local difference",overlap.max())
    assert out.notna().all().all()
    out.to_csv(OUTPUT/("benchmark_csi300.csv" if csi300 else "benchmark_closes.csv"))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csi300",action="store_true")
    fetch(parser.parse_args().csi300)
