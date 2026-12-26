"""为原始 Prompt 接口生成静态 K 线图与历史交易图。"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd


class CoursePlots:
    def __init__(self, directory: Path):
        self.directory = directory

    def plot_kline(self, state, info, save_dir, mode="valid"):
        directory = self.directory / "plots" / "kline"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{info['date']}.png"
        price = state["price"][["open", "high", "low", "close", "volume"]].copy()
        mpf.plot(price, type="candle", volume=True, style="yahoo", mav=(5, 10, 20),
                 title=f"{info['symbol']} through {info['date']}",
                 savefig={"fname": str(path), "dpi": 110, "bbox_inches": "tight"})
        return str(path)

    def plot_trading(self, records, info, save_dir):
        if not records["date"]:
            return None
        directory = self.directory / "plots" / "trading"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{info['date']}.png"
        figure, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        dates = pd.to_datetime(records["date"])
        axes[0].plot(dates, records["price"], color="#24548a")
        for action, marker, color in (("BUY", "^", "#b53d3d"), ("SELL", "v", "#23836b")):
            selected = [index for index, value in enumerate(records["action"]) if value == action]
            axes[0].scatter(dates[selected], [records["price"][index] for index in selected],
                            marker=marker, color=color, label=action)
        axes[0].set_ylabel("Price CNY")
        axes[0].legend()
        axes[1].plot(dates, records["total_profit"], color="#23836b")
        axes[1].set_ylabel("Account return %")
        axes[0].set_title(f"{info['symbol']} observed trading history through {info['date']}")
        figure.autofmt_xdate()
        figure.tight_layout()
        figure.savefig(path, dpi=110)
        plt.close(figure)
        return str(path)


def plot_equity(agent_curve, benchmark_curve, path: Path, symbol: str, mode: str):
    figure, axis = plt.subplots(figsize=(10, 5))
    for name, curve in (("FinAgent", agent_curve), ("Buy and hold", benchmark_curve)):
        axis.plot(pd.to_datetime(curve["date"]), curve["equity"] / curve["equity"].iloc[0], label=name)
    axis.set_title(f"{symbol} {mode} | next-open execution, fees included")
    axis.set_ylabel("Normalized equity")
    axis.legend()
    axis.grid(alpha=0.2)
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)
