import baostock as bs
import pandas as pd
from pathlib import Path
import time

START = "2023-01-01"
END = "2026-11-11"

OUT = Path("market_data_2024_2026")
OUT.mkdir(exist_ok=True)

POOL = OUT / "universe"
POOL.mkdir(exist_ok=True)

def fetch(rs):
    if rs.error_code != "0":
        raise RuntimeError(rs.error_msg)
    rows = []
    while rs.next():
        rows.append(rs.get_row_data())
    if rs.error_code != "0":
        raise RuntimeError(rs.error_msg)
    df = pd.DataFrame(rows, columns=rs.fields)
    if df.empty:
        raise RuntimeError("Empty response")
    return df

def save(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)

def retry(fn):
    for attempt in range(3):
        try:
            return fn()
        except Exception as e:
            print("Retry:", str(e), flush=True)
            if attempt == 2:
                raise
            time.sleep(2)

def history(code, fields, flag):
    return retry(lambda: fetch(
        bs.query_history_k_data_plus(
            code,
            fields,
            start_date=START,
            end_date=END,
            frequency="d",
            adjustflag=flag
        )
    ))

login = bs.login()
if login.error_code != "0":
    raise RuntimeError(login.error_msg)

failed = []

try:
    print("===== TRADING CALENDAR =====")

    calendar = retry(lambda: fetch(
        bs.query_trade_dates(
            start_date=START,
            end_date=END
        )
    ))
    save(calendar, OUT / "calendar.csv")

    dates = pd.DatetimeIndex(pd.to_datetime(
        calendar.loc[
            calendar["is_trading_day"] == "1",
            "calendar_date"
        ]
    )).sort_values()

    if dates.empty:
        raise RuntimeError("No trading dates")

    print("===== HISTORICAL CSI300 =====")

    # Fetch weekly historical snapshots
    weekly = pd.Series(dates, index=dates)
    weekly = weekly.groupby(
        dates.to_period("W-SUN")
    ).first()

    snapshots = []

    for i, day in enumerate(weekly, 1):
        day = day.strftime("%Y-%m-%d")
        path = POOL / f"{day}.csv"

        if path.exists():
            df = pd.read_csv(path)
        else:
            df = retry(lambda: fetch(
                bs.query_hs300_stocks(date=day)
            ))
            df["query_date"] = day
            save(df, path)

        if df["code"].nunique() != 300:
            raise RuntimeError(
                f"Unexpected universe size: {day}"
            )

        if (pd.to_datetime(df["updateDate"])
                > pd.Timestamp(day)).any():
            raise RuntimeError(
                f"Future universe date: {day}"
            )

        snapshots.append(df)

        print(
            f"Universe [{i}/{len(weekly)}] {day}",
            flush=True
        )

    universe = pd.concat(
        snapshots, ignore_index=True
    )

    save(universe, OUT / "hs300_history.csv")

    stocks = sorted(universe["code"].unique())

    print("Unique stocks:", len(stocks))

    print("===== INDEX DATA =====")

    index_fields = (
        "date,code,open,high,low,close,"
        "preclose,volume,amount,pctChg"
    )

    for name, code in [
        ("CSI300", "sh.000300"),
        ("CSI500", "sh.000905"),
        ("CSI800", "sh.000906")
    ]:
        path = OUT / f"{name}.csv"

        if not path.exists():
            save(
                history(code, index_fields, "3"),
                path
            )

        print(name, "OK", flush=True)

    print("===== STOCK DAILY DATA =====")

    fields = (
        "date,code,open,high,low,close,"
        "preclose,volume,amount,adjustflag,"
        "turn,tradestatus,pctChg,isST"
    )

    for i, code in enumerate(stocks, 1):
        symbol = code.replace(".", "").upper()

        for name, flag in [
            ("raw", "3"),
            ("adjusted", "1")
        ]:
            path = OUT / f"{symbol}_{name}.csv"

            if path.exists():
                continue

            try:
                save(
                    history(code, fields, flag),
                    path
                )
            except Exception as e:
                failed.append(
                    (code, name, str(e))
                )

        print(
            f"[{i}/{len(stocks)}] {symbol}",
            flush=True
        )

    save(
        pd.DataFrame(
            failed,
            columns=["stock", "type", "error"]
        ),
        OUT / "failed.csv"
    )

    print("\n===== DOWNLOAD SUMMARY =====")
    print("Start:", START)
    print("End:", END)
    print("Trading days:", len(dates))
    print("Universe snapshots:", len(snapshots))
    print("Unique stocks:", len(stocks))

    print("Raw files:",
          len(list(OUT.glob("*_raw.csv"))))

    print("Adjusted files:",
          len(list(OUT.glob("*_adjusted.csv"))))

    print("Failed downloads:", len(failed))
    print("Finished.")

finally:
    bs.logout()
