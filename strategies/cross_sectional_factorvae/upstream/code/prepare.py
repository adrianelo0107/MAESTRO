"""Build a point-in-time all-A-share panel from the Qlib daily provider."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "RESI5",
    "WVMA5",
    "RSQR5",
    "KLEN",
    "RSQR10",
    "CORR5",
    "CORD5",
    "CORR10",
    "ROC60",
    "RESI10",
    "VSTD5",
    "RSQR60",
    "CORR60",
    "WVMA60",
    "STD5",
    "RSQR20",
    "CORD60",
    "CORD10",
    "CORR20",
    "KLOW",
]
ROOT = Path(__file__).resolve().parents[1]
PROVIDER = Path.home() / "quant_shared/data/qlib/cn_data"
SPLITS = {
    "train": ("2010-01-01", "2017-12-31"),
    "valid": ("2018-01-01", "2018-12-31"),
    "test": ("2019-01-01", "2020-12-31"),
}


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def intervals(provider, pool):
    return pd.read_csv(
        provider / "instruments" / (pool + ".txt"),
        sep="\t",
        header=None,
        names=["ticker", "start", "end"],
        dtype=str,
    )


def membership(table, tickers, calendar):
    positions = {v: i for i, v in enumerate(tickers)}
    out = np.zeros((len(tickers), len(calendar)), bool)
    for t, begin, end in table.itertuples(index=False, name=None):
        if t in positions:
            lo, hi = np.searchsorted(calendar, np.datetime64(begin)), np.searchsorted(
                calendar, np.datetime64(end), side="right"
            )
            out[positions[t], lo:hi] = True
    return out


def prepare(provider, dest):
    import qlib
    from qlib.constant import REG_CN
    from qlib.data import D
    from qlib.contrib.data.loader import Alpha158DL

    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "manifest.json").is_file():
        meta = json.loads((dest / "manifest.json").read_text())
        if meta["source"] != str(provider.resolve()) or meta["features"] != FEATURES:
            raise ValueError("Existing panel belongs to another data contract")
        return
    qlib.init(
        provider_uri=str(provider.resolve()),
        region=REG_CN,
        kernels=6,
        expression_cache=None,
        dataset_cache=None,
    )
    calendar = np.array(
        D.calendar(start_time="2009-11-01", end_time="2020-12-31"), dtype="datetime64[D]"
    )
    all_a = intervals(provider, "all")
    all_a = all_a[all_a.ticker.str.fullmatch(r"SH(?:60[0135]|68[89])\d{3}|SZ(?:00[0123]|30[01])\d{3}")]
    all_a = all_a[(all_a.start <= "2020-12-31") & (all_a.end >= "2009-11-01")]
    tickers = np.array(sorted(all_a.ticker.unique()))
    member = membership(all_a, tickers, calendar)
    index = membership(intervals(provider, "csi300"), tickers, calendar)
    fields, names = Alpha158DL.get_feature_config()
    mapping = dict(zip(names, fields))
    expr = [mapping[n] for n in FEATURES] + ["$close", "$volume"]
    dates = pd.DatetimeIndex(calendar)
    shape = (*member.shape, len(FEATURES))
    features = np.lib.format.open_memmap(dest / "features.npy", mode="w+", dtype="f4", shape=shape)
    close = np.full(member.shape, np.nan, dtype="f4")
    trade = np.zeros_like(member)
    for start in range(0, len(tickers), 96):
        batch = tickers[start : start + 96].tolist()
        frame = D.features(
            batch, expr, start_time=str(calendar[0]), end_time=str(calendar[-1]), freq="day"
        )
        if frame.index.has_duplicates:
            raise ValueError("Duplicate stock-date rows")
        frame = frame.reindex(
            pd.MultiIndex.from_product([batch, dates], names=["instrument", "datetime"])
        )
        data = frame.to_numpy(dtype="f4").reshape(len(batch), len(dates), len(expr))
        part = slice(start, start + len(batch))
        features[part] = data[:, :, :-2]
        close[part] = data[:, :, -2]
        trade[part] = (
            member[part]
            & np.isfinite(close[part])
            & (close[part] > 0)
            & np.isfinite(data[:, :, -1])
            & (data[:, :, -1] > 0)
        )
        if start % 480 == 0:
            print("loaded", start + len(batch), "/", len(tickers), flush=True)
    training = (
        trade
        & ((calendar >= np.datetime64("2010-01-01")) & (calendar <= np.datetime64("2017-12-31")))[
            None, :
        ]
    )
    stats = []
    missing = []
    for col in range(len(FEATURES)):
        v = features[:, :, col]
        x = v[training]
        x = x[np.isfinite(x)]
        center = float(np.median(x))
        scale = float((np.median(np.abs(x - center)) + 1e-12) * 1.4826)
        stats.append([center, scale])
        missing.append(int((~np.isfinite(v) & trade).sum()))
        for i in range(0, len(tickers), 256):
            raw = v[i : i + 256]
            finite = np.isfinite(raw)
            raw[:] = np.where(finite, np.clip((raw - center) / scale, -3, 3), 0.0)
    features.flush()
    eligible = np.zeros_like(trade)
    cumulative = np.pad(trade.cumsum(1, dtype="i4"), ((0, 0), (1, 0)))
    eligible[:, 19:] = cumulative[:, 20:] - cumulative[:, :-20] == 20
    labels = np.full_like(close, np.nan)
    observed = trade[:, 1:-1] & trade[:, 2:]
    np.divide(close[:, 2:], close[:, 1:-1], out=labels[:, :-2], where=observed)
    labels[:, :-2] -= 1
    for name, array in [
        ("tickers", tickers),
        ("calendar", calendar),
        ("eligible", eligible),
        ("label", labels),
        ("csi300", index),
    ]:
        np.save(dest / (name + ".npy"), array)
    counts = {}
    for segment, (begin, end) in SPLITS.items():
        days = np.flatnonzero((calendar >= np.datetime64(begin)) & (calendar <= np.datetime64(end)))
        ids = days[:-2]
        keep = eligible[:, ids] & np.isfinite(labels[:, ids])
        counts[segment] = dict(
            days=len(ids),
            stocks=int(keep.any(1).sum()),
            rows=int(keep.sum()),
            first=str(calendar[ids[0]]),
            last=str(calendar[ids[-1]]),
            min_cross=int(keep.sum(0).min()),
            max_cross=int(keep.sum(0).max()),
        )
    meta = dict(
        source=str(provider.resolve()),
        qlib=qlib.__version__,
        features=FEATURES,
        expressions=expr,
        calendar=[str(calendar[0]), str(calendar[-1])],
        tickers=len(tickers),
        split_counts=counts,
        center_scale=stats,
        missing_feature_cells_on_trade_days=missing,
        instruments_sha256=digest(provider / "instruments/all.txt"),
        csi300_sha256=digest(provider / "instruments/csi300.txt"),
        sha256={p.name: digest(p) for p in sorted(dest.glob("*.npy"))},
    )
    source = provider.parents[1] / "source_manifest.json"
    if source.is_file():
        meta["source_archive_sha256"] = json.loads(source.read_text()).get("archive_sha256")
    save_json(dest / "manifest.json", meta)
    print(json.dumps(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", type=Path, default=PROVIDER)
    parser.add_argument("--panel", type=Path, default=ROOT / "panel")
    args = parser.parse_args()
    prepare(args.provider, args.panel)
