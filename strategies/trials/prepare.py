"""Build point-in-time TRIALS formation groups and close-execution arrays."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


LOOKBACK = 20
GROUPS = 5
NAMES = 60
SEED = 2026


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def raw_closes(provider, dates, stocks):
    calendar = pd.Index((provider / "calendars/day.txt").read_text().splitlines())
    days = calendar.get_indexer(dates)
    if min(days) < 0:
        raise ValueError("Incomplete Qlib calendar")
    out = np.full((len(days), len(stocks)), np.nan, np.float32)
    for col, code in enumerate(stocks):
        prefix = "sh" if code.startswith("6") else "sz"
        folder = provider / "features" / (prefix + code)
        fields = []
        for field in ("close", "factor"):
            path = folder / (field + ".day.bin")
            if not path.exists():
                break
            values = np.fromfile(path, dtype="<f4")
            idx = days - int(values[0])
            valid = (idx >= 0) & (idx < len(values)-1)
            data = np.full(len(days), np.nan, dtype=float)
            data[valid] = values[idx[valid]+1]
            fields.append(data)
        if len(fields) == 2:
            price, factor = fields
            good = np.isfinite(price) & (price > 0) & (factor > 0)
            out[good, col] = np.round(price[good] / factor[good], 2)
    return out


def prepare(panel, flags, provider, out):
    out.mkdir(exist_ok=True, parents=True)
    with np.load(panel) as f:
        dates, stocks, bars = (f[k] for k in ("dates", "stocks", "bars"))
    hi, op, lo, cl, vol, up, down = bars.transpose(2, 0, 1)
    raw = raw_closes(provider, dates, stocks)
    observed = (cl > 0) & (raw > 0) & (vol > 0)
    # Existing all-A execution replay uses intraday extremes on missing limit days.
    buy = observed & np.where(up > 0, cl < up, cl < hi)
    sell = observed & np.where(down > 0, cl > down, cl > lo)
    with np.load(flags) as f:
        idx = pd.Index(dates).get_indexer(f["dates"])
        np.testing.assert_array_equal(f["stocks"], stocks)
        assert (idx >= 0).all()
        buy[idx] = observed[idx] & ~f["limit_buy"]
        sell[idx] = observed[idx] & ~f["limit_sell"]
    valid = observed & (op > 0)
    valid20 = pd.DataFrame(valid).rolling(LOOKBACK).sum().to_numpy() == LOOKBACK
    amount = pd.DataFrame(np.where(valid, cl*vol, np.nan)).rolling(LOOKBACK).mean().to_numpy()
    # Stable, disjoint groups; adding a future listing never reassigns existing stocks.
    bucket = np.array([int.from_bytes(hashlib.sha256(f"{SEED}/{s}".encode()).digest()[:4],
                                      "little") % GROUPS for s in stocks])
    candidates = np.full((len(dates), GROUPS, NAMES), -1, np.int32)
    for d in range(LOOKBACK-1, len(dates)):
        for g in range(GROUPS):
            ids = np.flatnonzero(valid20[d] & (bucket == g))
            if len(ids) >= NAMES:
                ranks = np.argsort(-amount[d, ids], kind="stable")[:NAMES]
                candidates[d, g] = np.sort(ids[ranks])
    def forward_fill(values):
        return pd.DataFrame(values).ffill().to_numpy(dtype=np.float32, copy=True)
    marked = forward_fill(np.where(observed, cl, np.nan))
    price = forward_fill(np.where(observed, raw, np.nan))
    prev = np.roll(marked, 1, axis=0)
    prev[0] = np.nan
    rel = np.divide(marked, prev, out=np.ones_like(marked), where=prev > 0)
    features = np.log(np.where(valid[..., None], np.stack([op, cl, vol], axis=-1), 1.0))
    arrays = dict(dates=dates, stocks=stocks, features=features, candidates=candidates,
                  adjusted=marked, raw=price, rel=rel, observed=observed, buy=buy, sell=sell)
    for name, array in arrays.items():
        np.save(out / f"{name}.npy", array, allow_pickle=False)
    relevant = dates >= "2018-01-01"
    assert (candidates[relevant] >= 0).all()
    info = dict(panel_sha256=digest(panel), flags_sha256=digest(flags),
                qlib_calendar_sha256=digest(provider/"calendars/day.txt"), first=dates[0],
                last=dates[-1], stocks=len(stocks), groups=GROUPS, candidates_per_group=NAMES,
                missing_raw_traded=int(((vol > 0) & (cl > 0) & ~(raw > 0)).sum()),
                pool_size_test_range=[int(x) for x in (valid20[dates >= "2024"].sum(1).min(),
                                                       valid20[dates >= "2024"].sum(1).max())])
    (out/"source.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("panel", "flags", "provider", "out"):
        p.add_argument(key, type=Path)
    prepare(**vars(p.parse_args()))
