"""Check label timing against provider closes and archive the shared evaluation inputs."""

import json

import numpy as np
import pandas as pd
import qlib
from qlib.constant import REG_CN
from qlib.data import D

from prepare import ROOT, SPLITS, save_json


def audit():
    path = ROOT / "panel"
    meta = json.loads((path / "manifest.json").read_text())
    qlib.init(provider_uri=meta["source"], region=REG_CN, kernels=1)
    dates = np.load(path / "calendar.npy")
    tickers = np.load(path / "tickers.npy")
    labels = np.load(path / "label.npy", mmap_mode="r")
    eligible = np.load(path / "eligible.npy", mmap_mode="r")
    index = np.load(path / "csi300.npy", mmap_mode="r")
    checked = {}
    rng = np.random.default_rng(2022)
    for part, (start, end) in SPLITS.items():
        days = np.flatnonzero((dates >= np.datetime64(start)) & (dates <= np.datetime64(end)))
        usable = days[:-2]
        count = 0
        for day in usable[[0, len(usable) // 2, -1]]:
            available = np.flatnonzero(eligible[:, day] & np.isfinite(labels[:, day]))
            selected = rng.choice(available, size=8, replace=False)
            frame = D.features(
                tickers[selected].tolist(),
                ["$close", "$volume"],
                start_time=str(dates[day + 1]),
                end_time=str(dates[day + 2]),
            )
            for i in selected:
                quotes = frame.xs(tickers[i], level="instrument").sort_index()
                np.testing.assert_array_equal(
                    quotes.index.values.astype("datetime64[D]"), dates[day + 1 : day + 3]
                )
                assert (quotes["$volume"] > 0).all()
                price = quotes["$close"].to_numpy()
                np.testing.assert_allclose(price[1] / price[0] - 1, labels[i, day], rtol=1e-6, atol=1e-8)
                count += 1
        checked[part] = count
    out = ROOT / "exports"
    out.mkdir(exist_ok=True)
    sig = np.r_[days[0] - 1, days]
    scored = np.isin(sig, usable)
    np.savez_compressed(
        out / "test_targets.npz",
        calendar=dates[sig],
        tickers=tickers,
        label=labels[:, sig].T,
        eligible=eligible[:, sig].T,
        csi300=index[:, sig].T,
        scored=scored,
    )
    save_json(
        out / "audit.json",
        dict(
            checked_ticker_dates=checked,
            test_signal_dates=len(sig),
            scored_dates=int(scored.sum()),
            scored_rows=int((np.isfinite(labels[:, usable]) & eligible[:, usable]).sum()),
        ),
    )


if __name__ == "__main__":
    audit()
