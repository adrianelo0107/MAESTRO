"""复用作者环境接口，补充 A 股执行和严格的历史信息截止。"""

import math

import numpy as np
import pandas as pd

from finagent.data.dataset import Dataset
from finagent.environment.trading import EnvironmentTrading

from cufel.config import Settings


class CourseDataset(Dataset):
    def _load_prices(self):
        prices = super()._load_prices()
        for symbol, frame in prices.items():
            source = pd.read_parquet(f"{self.price_path}/{symbol}.parquet")
            source["timestamp"] = pd.to_datetime(source["timestamp"])
            extras = source[["timestamp", "adjustment_factor", "up_limit", "down_limit"]]
            prices[symbol] = frame.merge(extras, on="timestamp", validate="one_to_one")
        return prices


class AShareEnvironment(EnvironmentTrading):
    def __init__(self, dataset, symbol: str, settings: Settings,
                 start_date: str, end_date: str):
        self.settings = settings
        super().__init__(
            mode="valid", dataset=dataset, selected_asset=symbol,
            start_date=start_date, end_date=end_date,
            look_back_days=settings.look_back_days, look_forward_days=0,
            initial_amount=settings.initial_amount,
            transaction_cost_pct=settings.commission_rate,
        )
        # 第一个交易日的决策使用前一交易日收盘信息。
        self.init_day -= 1
        if self.init_day < settings.look_back_days:
            raise ValueError(f"{symbol} 的信号前历史不足 {settings.look_back_days} 个交易日。")
        if self.end_day <= self.init_day:
            raise ValueError(f"{symbol} 的评估区间内没有可执行的交易日。")
        self.reset()

    def get_current_price(self):
        return float(self.prices_df.iloc[self.day]["close"])

    def get_state(self):
        first = max(0, self.day - self.look_back_days)
        price = self.prices_df.iloc[first:self.day + 1].copy()
        # 只使用信号日及更早的复权因子，图表最新价与实际价格一致。
        scale = price["adjustment_factor"] / price["adjustment_factor"].iloc[-1]
        for column in ("open", "high", "low", "close"):
            price[column] = price[column] * scale
        price["adj_close"] = price["close"]
        cutoff = self.prices_df.index[self.day]
        news = self.news_df.loc[
            (self.news_df.index >= price.index[0]) & (self.news_df.index <= cutoff)
        ].copy()
        assert price.index.max() <= cutoff
        return {"price": price, "news": news, "guidance": None,
                "sentiment": None, "economic": None}

    def _info(self):
        previous = self.prices_df.index[max(0, self.day - 1)].strftime("%Y-%m-%d")
        current = self.date.strftime("%Y-%m-%d")
        gaps = [interval for interval in getattr(self.dataset, "unavailable_news_intervals", [])
                if interval["end"] > previous and interval["start"] <= current]
        headlines = [interval for interval in getattr(self.dataset, "headline_only_intervals", [])
                     if interval["end"] > previous and interval["start"] <= current]
        availability = "News availability is determined by company-name matching in the course resource."
        if gaps:
            availability += " Course news is unavailable for " + ", ".join(
                item["start"] + " through " + item["end"] for item in gaps
            ) + ". Missing coverage does not establish that no company news occurred."
        if headlines:
            availability += " Some dates provide headlines only, with article bodies unavailable."
        return {
            "symbol": self.symbol, "asset_type": self.asset_type,
            "day": int(self.day), "date": self.date.strftime("%Y-%m-%d"),
            "previous_date": previous, "news_availability": availability,
            "knowledge_cutoff": self.date.strftime("%Y-%m-%d") + "T23:59:59+08:00",
            "price": float(self.price), "value": float(self.value),
            "cash": float(self.cash), "position": int(self.position),
            "ret": float(self.ret), "discount": 1.0,
            "total_profit": float(self.total_profit),
            "total_return": float(self.value / self.initial_amount - 1),
            "action": self.action,
        }

    def reset(self, **kwargs):
        self.day = self.init_day
        self.value = float(self.initial_amount)
        self.cash = float(self.initial_amount)
        self.position = 0
        self.ret = 0.0
        self.date = self.get_current_date()
        self.price = self.get_current_price()
        self.discount = 1.0
        self.total_return = 0.0
        self.total_profit = 0.0
        self.action = "HOLD"
        self.last_buy_date = None
        self.fills = []
        self.equity_records = [{
            "date": self.date.strftime("%Y-%m-%d"), "equity": self.value,
            "cash": self.cash, "position": 0, "return": 0.0,
        }]
        self.last_execution = {}
        return self.get_state(), self._info()

    def _fee(self, notional: float, selling: bool) -> float:
        commission = max(self.settings.minimum_commission,
                         notional * self.settings.commission_rate)
        stamp = notional * self.settings.stamp_duty_rate if selling else 0.0
        return commission + stamp + notional * self.settings.transfer_fee_rate

    def _execute(self, action: int, row, execution_date):
        price = float(row["open"])
        blocked = ""
        quantity = 0
        fee = 0.0
        self.action = "HOLD"
        if action == 0:
            return quantity, fee, blocked
        if float(row["volume"]) <= 0 or price <= 0:
            return quantity, fee, "NO_LIQUIDITY"
        limit = row["up_limit"] if action > 0 else row["down_limit"]
        if pd.isna(limit):
            return quantity, fee, "LIMIT_DATA_MISSING"
        if action > 0 and price >= float(limit) - 1e-6:
            return quantity, fee, "AT_UPPER_LIMIT"
        if action < 0 and price <= float(limit) + 1e-6:
            return quantity, fee, "AT_LOWER_LIMIT"
        if action > 0:
            approximate_cost = price * (1 + self.settings.commission_rate + self.settings.transfer_fee_rate)
            quantity = int(self.cash / approximate_cost / self.settings.lot_size) * self.settings.lot_size
            while quantity > 0 and quantity * price + self._fee(quantity * price, False) > self.cash:
                quantity -= self.settings.lot_size
            if quantity <= 0:
                return 0, 0.0, "CASH_BELOW_ONE_LOT"
            fee = self._fee(quantity * price, False)
            self.cash -= quantity * price + fee
            self.position += quantity
            self.last_buy_date = execution_date
            self.action = "BUY"
        else:
            if self.last_buy_date is not None and self.last_buy_date >= execution_date:
                return 0, 0.0, "T_PLUS_ONE"
            quantity = int(self.position)
            if quantity <= 0:
                return 0, 0.0, "NO_POSITION"
            fee = self._fee(quantity * price, True)
            self.cash += quantity * price - fee
            self.position = 0
            self.action = "SELL"
        self.fills.append({
            "date": execution_date.strftime("%Y-%m-%d"), "action": self.action,
            "quantity": quantity, "price": price, "fee": fee,
        })
        return quantity, fee, blocked

    def step(self, action: int = 0):
        if self.day >= self.end_day:
            raise ValueError("回测已结束。")
        if action not in (-1, 0, 1):
            raise ValueError("交易动作应为 SELL、HOLD 或 BUY 对应的 -1、0、1。")
        signal_date = self.get_current_date()
        before = self.value
        self.day += 1
        row = self.prices_df.iloc[self.day]
        self.date = self.get_current_date()
        quantity, fee, blocked = self._execute(action, row, self.date)
        self.price = self.get_current_price()
        self.value = float(self.cash + self.position * self.price)
        self.ret = self.value / before - 1
        self.total_return = self.value / self.initial_amount - 1
        self.total_profit = self.total_return * 100
        self.last_execution = {
            "signal_date": signal_date.strftime("%Y-%m-%d"),
            "execution_date": self.date.strftime("%Y-%m-%d"),
            "requested_action": {1: "BUY", -1: "SELL", 0: "HOLD"}[action],
            "executed_action": self.action, "quantity": quantity, "fee": fee,
            "blocked_reason": blocked,
            "open": float(row["open"]), "close": self.price,
        }
        self.equity_records.append({
            "date": self.date.strftime("%Y-%m-%d"), "equity": self.value,
            "cash": self.cash, "position": self.position, "return": self.ret,
        })
        done = self.day >= self.end_day
        return self.get_state(), self.ret, done, False, self._info()


def performance(environment: AShareEnvironment) -> dict:
    curve = pd.DataFrame(environment.equity_records)
    equity = curve["equity"].astype(float)
    returns = curve["return"].iloc[1:].astype(float)
    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1)
    volatility = float(returns.std(ddof=0)) if len(returns) else 0.0
    annualized = math.expm1(math.log1p(total_return) * 252 / len(returns)) if len(returns) else 0.0
    return {
        "total_return": total_return,
        "annualized_return": annualized,
        "sharpe": float(returns.mean() / volatility * np.sqrt(252)) if volatility > 0 else 0.0,
        "max_drawdown": float((1 - equity / equity.cummax()).max()),
        "final_equity": float(equity.iloc[-1]),
        "trading_days": len(returns), "fills": len(environment.fills),
        "total_fees": float(sum(fill["fee"] for fill in environment.fills)),
    }
