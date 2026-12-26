"""Fetch financial statements preceding the CUFEL archive, retaining the dates of the available versions."""
from pathlib import Path
import hashlib
import time

import pandas as pd
import requests

DEST = Path(__file__).resolve().parents[2]/"out/universe_2024_26/early_statements"
URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"


def historical_archive():
    """Pinned snapshot of BaoStock quarterly records, each with its original publication date."""
    sha="fb9ed6ec048047278fcf5d4beadd722ded3c945612e354fd5adc7ee17b611e29"
    path=DEST/"baostock_quarters.parquet"
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==sha:
        return
    url=("https://huggingface.co/datasets/ANTICH/traderharness-ashare-5y/resolve/"
         "3bf5151ab3e94851bb09dd8ade815563c44b15a6/fundamentals.parquet")
    r=requests.get(url,timeout=90);r.raise_for_status()
    assert hashlib.sha256(r.content).hexdigest()==sha
    path.write_bytes(r.content)


def download(kind,period):
    is_income = kind=="inc"
    table = "RPT_F10_FINANCE_GINCOME" if is_income else "RPT_DMSK_FN_BALANCE"
    fields = ["SECURITY_CODE","REPORT_DATE","NOTICE_DATE"]
    measures = {"BASIC_EPS":"B003000000","NETPROFIT":"B002000000","OPERATE_INCOME":"B001100000"} if is_income else {"TOTAL_EQUITY":"A003000000"}
    if is_income:
        fields += ["UPDATE_DATE"]
    pages=[]
    page=1
    while True:
        params=dict(reportName=table,columns=",".join(fields+list(measures)),
                    filter=f"(REPORT_DATE='{period}')",pageSize=500,pageNumber=page,
                    sortColumns="SECURITY_CODE",sortTypes="1")
        for attempt in range(4):
            try:
                response=requests.get(URL,params=params,timeout=30)
                response.raise_for_status()
                result=response.json()["result"]
                rows=result["data"]
                break
            except (requests.RequestException,ValueError,TypeError,KeyError):
                if attempt==3:
                    raise
                time.sleep(2**attempt)
        pages.extend(rows)
        if page>=result["pages"]:
            assert len(pages)==result["count"]
            break
        page+=1
    frame=pd.DataFrame(pages).rename(columns={"SECURITY_CODE":"Stkcd","REPORT_DATE":"Accper",**measures})
    times=frame[["NOTICE_DATE","UPDATE_DATE"] if is_income else ["NOTICE_DATE"]].apply(pd.to_datetime)
    frame["DeclareDate"]=times.max(axis=1)
    frame["Typrep"]="A"
    dest=DEST/f"{kind}_{period}.parquet"
    temp=dest.with_suffix(".tmp")
    frame.to_parquet(temp,index=False)
    temp.replace(dest)
    print(dest.name,len(frame),flush=True)


if __name__=="__main__":
    DEST.mkdir(parents=True,exist_ok=True)
    historical_archive()
    for kind,dates in [("bal",["2023-09-30"]),("inc",["2022-09-30","2022-12-31","2023-03-31","2023-06-30","2023-09-30","2023-12-31"])]:
        for day in dates:
            if not (DEST/f"{kind}_{day}.parquet").exists():
                download(kind,day)
