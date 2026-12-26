"""Daily cross sections. Calendar indices and membership depend only on the signal date."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from prepare import ROOT, SPLITS


class Panel:
    def __init__(self, path=ROOT / "panel", device="cuda"):
        self.device = torch.device(device)
        self.calendar = np.load(path / "calendar.npy")
        self.tickers = np.load(path / "tickers.npy")
        self.labels = np.load(path / "label.npy")
        self.csi300 = np.load(path / "csi300.npy")
        self.eligible = np.load(path / "eligible.npy")
        self.ids = [np.flatnonzero(column) for column in self.eligible.T]
        self.features = torch.from_numpy(np.load(path / "features.npy")).to(device)
        self.offset = torch.arange(-19, 1, device=device)
        self.days = {}
        for name, (start, end) in SPLITS.items():
            indices = np.flatnonzero(
                (self.calendar >= np.datetime64(start)) & (self.calendar <= np.datetime64(end))
            )
            self.days[name] = indices[:-2]
        self.signal_days = np.arange(self.days["test"][0] - 1, len(self.calendar))

    def batch(self, days, with_labels=False):
        size = max(len(self.ids[d]) for d in days)
        ids = np.zeros((len(days), size), dtype=np.int64)
        eligible = np.zeros_like(ids, dtype=bool)
        for i, day in enumerate(days):
            stocks = self.ids[day]
            ids[i, : len(stocks)] = stocks
            eligible[i, : len(stocks)] = True
        ids_gpu = torch.as_tensor(ids, device=self.device)
        dates = torch.as_tensor(days, device=self.device)
        x = self.features[ids_gpu[:, :, None], dates[:, None, None] + self.offset]
        result = x, torch.as_tensor(eligible, device=self.device)
        if with_labels:
            labels = torch.as_tensor(self.labels[ids, days[:, None]] * 100, device=self.device)
            return *result, labels
        return result


def rank_ic(scores, labels):
    valid = np.isfinite(labels)
    a, b = rankdata(scores[valid]), rankdata(labels[valid])
    a -= a.mean()
    b -= b.mean()
    return float((a @ b) / np.sqrt((a @ a) * (b @ b)))


@torch.inference_mode()
def predict_days(model, panel, days, batch_size, save=None, evaluation_days=None):
    model.eval()
    daily = []
    evaluation_days = set(days if evaluation_days is None else evaluation_days)
    if save is not None:
        shape = (len(days), len(panel.tickers))
        mean = np.full(shape, np.nan, dtype="f4")
        risk = np.full_like(mean, np.nan)
    for start in range(0, len(days), batch_size):
        group = days[start : start + batch_size]
        x, eligible = panel.batch(group)
        mu, sigma = model(x, eligible)
        mu, sigma = (mu / 100).cpu().numpy(), (sigma / 100).cpu().numpy()
        for j, day in enumerate(group):
            ids = panel.ids[day]
            pred, sd = mu[j, : len(ids)], sigma[j, : len(ids)]
            if not (np.isfinite(pred).all() and np.isfinite(sd).all() and (sd > 0).all()):
                raise FloatingPointError(f"Invalid prediction on {panel.calendar[day]}")
            if save is not None:
                mean[start + j, ids] = pred
                risk[start + j, ids] = sd
            if day in evaluation_days:
                y = panel.labels[ids, day]
                daily.append((str(panel.calendar[day]), np.isfinite(y).sum(), rank_ic(pred, y)))
    if save is not None:
        np.savez_compressed(
            save, days=days, calendar=panel.calendar[days], tickers=panel.tickers, mean=mean, risk=risk
        )
    frame = pd.DataFrame(daily, columns=["date", "stocks", "RankIC"])
    if len(frame) != len(evaluation_days) or not np.isfinite(frame.RankIC).all():
        raise ValueError("Missing daily RankIC")
    return frame
