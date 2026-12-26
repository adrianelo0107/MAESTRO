"""Dated implemented stock distributions used to separate bonus shares from cash."""
import time
import pandas as pd
import requests
from early_statements import URL, DEST

def download():
    args=dict(reportName="RPT_SHAREBONUS_DET",columns="SECUCODE,SECURITY_CODE,EX_DIVIDEND_DATE,EQUITY_RECORD_DATE,REPORT_DATE,NOTICE_DATE,BONUS_IT_RATIO,PRETAX_BONUS_RMB",
              filter="(EX_DIVIDEND_DATE>='2024-01-01')(EX_DIVIDEND_DATE<='2026-11-12')(BONUS_IT_RATIO>0)",
              pageSize=500,sortColumns="SECUCODE,EX_DIVIDEND_DATE,REPORT_DATE",sortTypes="1,1,1")
    rows=[]
    for page in range(1,100):
        for attempt in range(5):
            try:
                r=requests.get(URL,params=dict(args,pageNumber=page),timeout=25)
                r.raise_for_status(); data=r.json()["result"]; rows.extend(data["data"]); break
            except (requests.RequestException,TypeError,KeyError,ValueError):
                if attempt==4: raise
                time.sleep(2**attempt)
        if page==data["pages"]:break
    assert len(rows)==data["count"]
    df=pd.DataFrame(rows).drop_duplicates()
    assert len(df)==len(rows)
    df.to_csv(DEST.parent/"bonus_events.csv",index=False)

if __name__=="__main__": download()
