"""Recalculate the slide metrics using only published NAVs and Python's standard library."""
import csv
from math import sqrt
from pathlib import Path
from statistics import correlation, mean, stdev

ROOT = Path(__file__).resolve().parents[1]


def series(path, column):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    dates = [r["date"] for r in rows]
    assert dates == sorted(set(dates))
    return {r["date"]: float(r[column]) for r in rows}


def main():
    pools = "research/universe_backtest/results/three_pools/nav.csv"
    prices = {
        "OF1": series("strategies/cross_sectional_of1/results/nav.csv", "of1"),
        "MASTER": series(pools, "csi300_master"),
        "Dividend": series(pools, "csi300_dividend"),
        "CSI300": series(pools, "csi300_benchmark"),
    }
    dates = list(prices["OF1"])
    assert len(dates) == 692 and dates[0] == "2024-01-02" and dates[-1] == "2026-11-12"
    daily = {}
    print("Portfolio       CR        AR       SR       MDD")
    for name, values in prices.items():
        if name != "OF1":
            assert list(values) == ["2023-12-29", *dates] and values["2023-12-29"] == 1
        nav = [1., *(values[d] for d in dates)]
        returns = [b / a - 1 for a, b in zip(nav, nav[1:])]
        daily[name] = returns
        annual = nav[-1] ** (252 / len(returns)) - 1
        sharpe = mean(returns) / stdev(returns) * sqrt(252)
        peak, drawdown = 1., 0.
        for level in nav:
            peak = max(peak, level)
            drawdown = max(drawdown, 1 - level / peak)
        print(f"{name:10} {nav[-1]-1:8.2%} {annual:9.2%} {sharpe:8.3f} {drawdown:9.2%}")
    start = next(i for i, d in enumerate(dates) if d >= "2025-01-01")
    for model in ("OF1", "MASTER"):
        a, b = daily[model], daily["Dividend"]
        print(f"{model} vs dividend: {correlation(a,b):.2f} full, {correlation(a[start:],b[start:]):.2f} from 2025")
    down = [d for x, y, d in zip(daily["OF1"], daily["MASTER"], daily["Dividend"]) if x < 0 and y < 0]
    print(f"Dividend positive when both other strategies fell: {sum(x > 0 for x in down)} / {len(down)} days")


if __name__ == "__main__":
    main()
