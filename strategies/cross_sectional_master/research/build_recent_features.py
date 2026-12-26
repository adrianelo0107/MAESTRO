import numpy as np
import pandas as pd
from pathlib import Path
import qlib
from qlib.data import D
from qlib.contrib.data.loader import Alpha158DL

SRC = Path("market_data_2024_2026")
BIN = Path("qlib_recent")
OUT = Path("master_recent_features")

OUT.mkdir(exist_ok=True)

for folder in ["calendars", "instruments", "features"]:
    (BIN / folder).mkdir(parents=True, exist_ok=True)

# 1. Trading calendar
cal = pd.read_csv(SRC / "calendar.csv")

dates = pd.DatetimeIndex(pd.to_datetime(
    cal.loc[
        cal["is_trading_day"].astype(str) == "1",
        "calendar_date"
    ]
)).sort_values().unique()

date_pos = {d: i for i, d in enumerate(dates)}

(BIN / "calendars/day.txt").write_text(
    "\n".join(d.strftime("%Y-%m-%d") for d in dates)
    + "\n"
)

print("Trading days:", len(dates), flush=True)

# 2. Convert stock data into Qlib format
instruments = []

def write_bin(symbol, field, values, offset):
    folder = BIN / "features" / symbol.lower()
    folder.mkdir(exist_ok=True)

    arr = np.concatenate([
        np.array([offset], dtype="<f4"),
        np.asarray(values, dtype="<f4")
    ])

    arr.tofile(folder / f"{field}.day.bin")

files = sorted(SRC.glob("*_adjusted.csv"))

for i, path in enumerate(files, 1):
    symbol = path.name.replace("_adjusted.csv", "")
    raw_path = SRC / f"{symbol}_raw.csv"

    a = pd.read_csv(path, parse_dates=["date"])
    r = pd.read_csv(raw_path, parse_dates=["date"])

    a = a.drop_duplicates("date").set_index("date")
    r = r.drop_duplicates("date").set_index("date")

    a = a.sort_index()
    r = r.sort_index()

    common = dates.intersection(a.index)

    if len(common) == 0:
        continue

    start = common.min()
    end = common.max()
    idx = dates[(dates >= start) & (dates <= end)]

    a = a.reindex(idx)
    r = r.reindex(idx)

    def num(df, col):
        return pd.to_numeric(df[col], errors="coerce")

    raw_close = num(r, "close")
    adj_close = num(a, "close")

    factor = adj_close / raw_close.replace(0, np.nan)

    raw_volume = num(r, "volume")
    raw_amount = num(r, "amount")

    volume = raw_volume / factor.replace(0, np.nan)

    vwap = (
        raw_amount / raw_volume.replace(0, np.nan)
    ) * factor

    values = {
        "open": num(a, "open"),
        "high": num(a, "high"),
        "low": num(a, "low"),
        "close": adj_close,
        "volume": volume,
        "amount": raw_amount,
        "vwap": vwap,
        "factor": factor
    }

    valid = (
        (num(r, "tradestatus") == 1)
        & (raw_volume > 0)
    )

    for field, series in values.items():
        series = series.where(valid)
        series = series.replace(
            [np.inf, -np.inf], np.nan
        )

        write_bin(
            symbol,
            field,
            series.values,
            date_pos[start]
        )

    instruments.append(
        f"{symbol}\t{start:%Y-%m-%d}\t{end:%Y-%m-%d}"
    )

    if i % 25 == 0 or i == len(files):
        print(
            f"Converted stocks: {i}/{len(files)}",
            flush=True
        )

(BIN / "instruments/all.txt").write_text(
    "\n".join(instruments) + "\n"
)

# 3. Calculate original Alpha158 expressions
qlib.init(
    provider_uri=str(BIN.resolve()),
    region="cn",
    kernels=1
)

fields, names = Alpha158DL.get_feature_config()

assert len(fields) == 158
assert len(names) == 158

symbols = [
    x.split("\t")[0] for x in instruments
]

print("\nCalculating Alpha158...", flush=True)

stock = D.features(
    instruments=symbols,
    fields=fields,
    start_time=dates.min().strftime("%Y-%m-%d"),
    end_time=dates.max().strftime("%Y-%m-%d"),
    freq="day"
)

stock.columns = names

stock = stock.replace(
    [np.inf, -np.inf], np.nan
).astype("float32")

stock.to_pickle(OUT / "alpha158_raw.pkl")

print("Alpha158 shape:", stock.shape, flush=True)

# 4. Market features: original column order
market_parts = []
market_names = []

for name, code in [
    ("CSI300", "SH000300"),
    ("CSI500", "SH000905"),
    ("CSI800", "SH000906")
]:
    m = pd.read_csv(
        SRC / f"{name}.csv",
        parse_dates=["date"]
    )

    m = m.drop_duplicates("date")
    m = m.set_index("date").sort_index().reindex(dates)

    close = pd.to_numeric(m["close"], errors="coerce")
    amount = pd.to_numeric(m["amount"], errors="coerce")
    amount = amount.replace(0, np.nan)

    ret = close / close.shift(1) - 1

    features = {
        f"{code}_RET": ret
    }

    expressions = [
        f"Mask($close/Ref($close,1)-1,'{code}')"
    ]

    for w in [5, 10, 20, 30, 60]:
        features[f"{code}_RET_MEAN{w}"] = (
            ret.rolling(w, min_periods=1).mean()
        )

        features[f"{code}_RET_STD{w}"] = (
            ret.rolling(w, min_periods=1).std(ddof=1)
        )

        features[f"{code}_AMT_MEAN{w}"] = (
            amount.rolling(w, min_periods=1).mean()
            / amount
        )

        features[f"{code}_AMT_STD{w}"] = (
            amount.rolling(w, min_periods=1).std(ddof=1)
            / amount
        )

        expressions.extend([
            f"Mask(Mean($close/Ref($close,1)-1,{w}),'{code}')",
            f"Mask(Std($close/Ref($close,1)-1,{w}),'{code}')",
            f"Mask(Mean($amount,{w})/$amount,'{code}')",
            f"Mask(Std($amount,{w})/$amount,'{code}')"
        ])

    market_parts.append(pd.DataFrame(features))
    market_names.extend(expressions)

market = pd.concat(market_parts, axis=1)

assert market.shape[1] == 63

market = market.replace(
    [np.inf, -np.inf], np.nan
).astype("float32")

market.index.name = "datetime"

# Verify against original author feature order
original = pd.read_csv(
    "data/csi_market_information.csv",
    header=[0, 1],
    index_col=0,
    nrows=1
)

original_names = [
    str(c[1]) for c in original.columns
]

order_match = original_names == market_names

print("Market feature order match:", order_match)

market.to_pickle(OUT / "market63_raw.pkl")
market.to_csv(OUT / "market63_raw.csv")

# 5. Check historical constituent changes
u = pd.read_csv(
    SRC / "hs300_history.csv",
    parse_dates=["query_date"]
)

u["instrument"] = (
    u["code"].str.replace(".", "", regex=False)
    .str.upper()
)

snapshots = {
    day: set(g["instrument"])
    for day, g in u.groupby("query_date")
}

previous = None
changes = []

for day, current in sorted(snapshots.items()):
    if previous is not None:
        changes.append({
            "date": day,
            "added": len(current - previous),
            "removed": len(previous - current),
            "size": len(current)
        })

    previous = current

changes = pd.DataFrame(changes)

changes.to_csv(
    OUT / "universe_changes.csv",
    index=False
)

print("\n===== FEATURE SUMMARY =====")

print("Stock feature shape:", stock.shape)
print("Market feature shape:", market.shape)

print("Stock feature count:", stock.shape[1])
print("Market feature count:", market.shape[1])
print("Total input features:", stock.shape[1] + market.shape[1])

print("Market feature order match:", order_match)

print("\nStock feature missing ratio:")
print(stock.isna().mean().sort_values(
    ascending=False
).head(10))

print("\nMarket feature missing ratio:")
print(market.isna().mean().sort_values(
    ascending=False
).head(10))

print("\nConstituent change dates:")
print(changes.loc[
    changes["added"] > 0
].to_string(index=False))

print("\n===== SAVED FILES =====")

for path in OUT.iterdir():
    print(path.name, round(
        path.stat().st_size / 1024 / 1024, 2
    ), "MB")

print("\nFinished.")
