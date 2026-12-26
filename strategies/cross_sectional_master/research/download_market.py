import baostock as bs
import pandas as pd
from pathlib import Path
import time

START = "2020-06-01"
END = "2023-01-31"

OUT = Path("market_data")
OUT.mkdir(exist_ok=True)

pred = pd.read_csv("master_csi300_predictions.csv")
stocks = sorted(pred["instrument"].unique())

def convert_code(code):
    return code[:2].lower() + "." + code[2:]

fields = (
    "date,code,open,high,low,close,preclose,"
    "volume,amount,adjustflag,turn,"
    "tradestatus,pctChg,isST"
)

def query(code, fields, adjustflag):
    rs = bs.query_history_k_data_plus(
        code,
        fields,
        start_date=START,
        end_date=END,
        frequency="d",
        adjustflag=adjustflag
    )
    if rs.error_code != "0":
        raise RuntimeError(rs.error_msg)

    rows = []
    while rs.next():
        rows.append(rs.get_row_data())

    if rs.error_code != "0":
        raise RuntimeError(rs.error_msg)

    return pd.DataFrame(rows, columns=rs.fields)

def save_data(path, df):
    if df.empty:
        raise RuntimeError("Empty data")
    temp = path.with_suffix(".tmp")
    df.to_csv(temp, index=False)
    temp.replace(path)

login = bs.login()
if login.error_code != "0":
    raise RuntimeError(login.error_msg)

failed = []

try:
    for i, stock in enumerate(stocks, 1):
        code = convert_code(stock)

        for name, flag in [
            ("raw", "3"),
            ("adjusted", "1")
        ]:
            path = OUT / f"{stock}_{name}.csv"

            if path.exists() and path.stat().st_size > 100:
                continue

            for attempt in range(3):
                try:
                    df = query(code, fields, flag)
                    save_data(path, df)
                    break
                except Exception as e:
                    print(stock, name, str(e))
                    time.sleep(2)
            else:
                failed.append((stock, name))

        print(f"[{i}/{len(stocks)}] {stock}", flush=True)

    print("Downloading CSI300 benchmark...")

    benchmark = query(
        "sh.000300",
        "date,code,open,high,low,close,"
        "preclose,volume,amount,pctChg",
        "3"
    )
    save_data(OUT / "CSI300.csv", benchmark)

    print("Downloading trading calendar...")

    rs = bs.query_trade_dates(
        start_date=START,
        end_date=END
    )
    if rs.error_code != "0":
        raise RuntimeError(rs.error_msg)

    rows = []
    while rs.next():
        rows.append(rs.get_row_data())

    calendar = pd.DataFrame(rows, columns=rs.fields)
    save_data(OUT / "calendar.csv", calendar)

finally:
    bs.logout()

pd.DataFrame(
    failed, columns=["stock", "type"]
).to_csv("download_failed.csv", index=False)

print("\n===== DOWNLOAD SUMMARY =====")
print("Total stocks:", len(stocks))
print("Raw files:", len(list(OUT.glob("*_raw.csv"))))
print("Adjusted files:", len(list(OUT.glob("*_adjusted.csv"))))
print("Failed downloads:", len(failed))
print("Finished.")
