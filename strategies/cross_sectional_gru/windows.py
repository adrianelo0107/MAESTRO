"""Signal-time filters and next-close return targets on the market calendar."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "experiment.json").read_text())


class Windows:
    def __init__(self, archive, pool):
        self.dates = archive["dates"]
        all_stock = archive["stocks"]
        bars = archive["bars"]
        membership = archive[pool] if pool != "all_a" else np.ones(bars.shape[:2], bool)
        stock_mask = membership.any(axis=0)
        self.stocks = all_stock[stock_mask]
        self.bars = np.ascontiguousarray(bars[:, stock_mask, :])
        self.close = self.bars[:, :, 3]
        self.x = self.bars[:, :, :5].copy()
        valid = np.isfinite(self.x).all(axis=2) & (self.x > 0).all(axis=2)
        self.x[~valid] = np.nan
        self.traded = valid
        count = np.vstack([np.zeros((1, len(self.stocks)), np.int32), np.cumsum(valid, axis=0, dtype=np.int32)])
        vol = np.vstack([np.zeros((1, len(self.stocks))), np.cumsum(np.nan_to_num(self.x[:, :, 4]), axis=0, dtype=np.float64)])
        length = CFG["lookback"]
        self.eligible = np.zeros_like(valid)
        self.mean_volume = np.ones_like(self.close)
        n = count[length:] - count[:-length]
        self.mean_volume[length-1:] = (vol[length:] - vol[:-length]) / np.maximum(n, 1)
        self.eligible[length-1:] = (valid & membership[:, stock_mask])[length-1:] & (n >= CFG["min_observations"])

    def split(self, part):
        begin, end = CFG["splits"][part]
        days = np.flatnonzero((self.dates >= begin) & (self.dates <= end))
        if part != "test":
            days = days[days + max(CFG["horizons"]) + 1 <= days[-1]]
        return days

    def scaler(self, days):
        # Uniform sampling of available (training anchor, stock, window offset) observations.
        rng = np.random.default_rng(CFG["seed"])
        day_idx, stock_idx = np.nonzero(self.eligible[days])
        samples = []
        remaining = CFG["clip_sample"]
        while remaining:
            draw = rng.integers(len(day_idx), size=remaining)
            d, s = days[day_idx[draw]], stock_idx[draw]
            past = d - rng.integers(CFG["lookback"], size=remaining)
            v = self.x[past, s].copy()
            v[:, :4] /= self.close[d, s, None]
            v[:, 4] /= self.mean_volume[d, s]
            v = v[np.isfinite(v).all(axis=1)]
            samples.append(v)
            remaining -= len(v)
        return np.quantile(np.vstack(samples), CFG["clip_quantiles"], axis=0).astype(np.float32)

    def inputs(self, d, ix, scaler):
        values = self.x[d-CFG["lookback"]+1:d+1, ix].transpose(1, 0, 2).copy()
        values[:, :, :4] /= self.close[d, ix, None, None]
        values[:, :, 4] /= self.mean_volume[d, ix, None]
        return np.ascontiguousarray(np.nan_to_num(np.clip(values, *scaler)))

    def targets(self, d, ix):
        raw = np.full((len(ix), len(CFG["horizons"])), np.nan, dtype=np.float32)
        normalized = raw.copy()
        for j, h in enumerate(CFG["horizons"]):
            last = d + 1 + h
            if last >= len(self.dates):
                continue
            ok = self.traded[d+1, ix] & self.traded[last, ix]
            raw[ok, j] = self.close[last, ix[ok]] / self.close[d+1, ix[ok]] - 1
            vals = raw[ok, j].astype(np.float64)
            if len(vals) >= 2 and vals.std() > 1e-12:
                normalized[ok, j] = (vals - vals.mean()) / vals.std()
        return normalized, raw

