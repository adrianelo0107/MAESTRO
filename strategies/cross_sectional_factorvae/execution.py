"""Shared course exchange and lot-aware Qlib dropout execution."""
import numpy as np
import pandas as pd
from qlib.backtest.exchange import Exchange
from qlib.backtest.decision import Order
from qlib.contrib.strategy import TopkDropoutStrategy


def block_flags(panel, dates, codes, missing_limits):
    with np.load(panel, allow_pickle=False) as data:
        calendar = pd.Index(data["dates"])
        names = data["stocks"]
        tickers = pd.Index(np.char.add(np.where(np.char.startswith(names,"6"), "SH", "SZ"),names))
        day_ids = calendar.get_indexer(dates.astype(str))
        stock_ids = tickers.get_indexer(codes)
        if (day_ids < 0).any() or (stock_ids < 0).any():
            raise ValueError("CUFEL execution panel does not cover the FactorVAE universe/calendar")
        bars = data["bars"][day_ids[:,None], stock_ids[None,:]]
    close, volume, upper, lower = bars[:,:,3:].transpose(2,0,1)
    trade = (close > 0) & (volume > 0) & np.isfinite(close) & np.isfinite(volume)
    has_upper = np.isfinite(upper) & (upper>0)
    has_lower = np.isfinite(lower) & (lower>0)
    buy = ~trade | (has_upper & (close >= upper))
    sell = ~trade | (has_lower & (close <= lower))
    uncertain = np.zeros_like(trade)
    uncertain[-1] = trade[-1] & np.isin([code[2:] for code in codes],missing_limits)
    pairs = pd.MultiIndex.from_product([pd.to_datetime(dates),codes],names=["datetime","instrument"])
    flags = pd.DataFrame({"limit_buy":buy.ravel(),"limit_sell":sell.ravel(),"uncertain":uncertain.ravel()},
                         index=pairs).reorder_levels(["instrument","datetime"]).sort_index()
    return flags


def course_execution(flags, dates, candidates, execution, trade_unit):
    whole_lots = trade_unit is not None

    class CourseExchange(Exchange):
        def _update_limit(self, limit_threshold):
            states = flags.reindex(self.quote_df.index)
            if states.isna().any().any():
                raise ValueError("Exchange quotes differ from the CUFEL calendar")
            unavailable = (self.quote_df["$close"].isna() | self.quote_df["$volume"].le(0)
                           | self.quote_df["$volume"].isna())
            for name in ("limit_buy","limit_sell"):
                self.quote_df[name] = states[name] | unavailable
                if self.allow_uncertain:
                    self.quote_df.loc[states.uncertain & ~unavailable,name] = False

        def __init__(self, allow_uncertain=False):
            self.allow_uncertain = allow_uncertain
            super().__init__(freq="day",codes=candidates,start_time=str(dates[0]),end_time=str(dates[-1]),
                             deal_price="close",trade_unit=trade_unit,**execution)
            if whole_lots and self.trade_w_adj_price:
                raise ValueError("Missing adjustment factor for whole-lot execution")

        def round_amount_by_trade_unit(self, deal_amount, factor=None, stock_id=None, start_time=None, end_time=None):
            if not whole_lots:
                return deal_amount
            factor = self._get_factor_or_raise_error(factor=factor,stock_id=stock_id,start_time=start_time,end_time=end_time)
            return np.floor((deal_amount*factor+1e-7)/trade_unit)*trade_unit/factor

        def _calc_trade_info_by_order(self, order, position, dealt_order_amount):
            if not whole_lots:
                return super()._calc_trade_info_by_order(order,position,dealt_order_amount)
            # Qlib normally exempts closing sales from lot rounding.
            requested = order.amount
            if order.direction==Order.SELL:
                order.amount = self.round_amount_by_trade_unit(
                    requested,stock_id=order.stock_id,start_time=order.start_time,end_time=order.end_time)
            try:
                result = super()._calc_trade_info_by_order(order,position,dealt_order_amount)
                lots = order.deal_amount*order.factor/trade_unit
                if not np.isclose(lots,round(lots),atol=1e-8,rtol=0):
                    raise ArithmeticError(f"Non-lot transaction for {order.stock_id}")
                return result
            finally:
                order.amount = requested

    class WholeLotDropout(TopkDropoutStrategy):
        """Keep raw share counts through adjustment events and settle the value in cash."""
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.last_factor = {}

        def generate_trade_decision(self, execute_result=None):
            start,end = self.trade_calendar.get_step_time(self.trade_calendar.get_trade_step())
            position = self.trade_position
            exchange = self.trade_exchange
            for stock in position.get_stock_list():
                factor = exchange.get_factor(stock,start,end)
                close = exchange.get_close(stock,start,end)
                if factor is None or close is None or not (np.isfinite(factor) and np.isfinite(close)):
                    continue
                previous = self.last_factor[stock]
                amount = position.get_stock_amount(stock)
                shares = amount*previous
                lots = round(shares/trade_unit)
                if not np.isclose(shares,lots*trade_unit,atol=1e-5,rtol=0):
                    raise ArithmeticError(f"Invalid raw share count for {stock}")
                rebased = lots*trade_unit/factor
                position.position["cash"] += (amount-rebased)*close
                position.position[stock]["amount"] = rebased
                self.last_factor[stock] = factor
            decision = super().generate_trade_decision(execute_result)
            for order in decision.get_decision():
                if order.direction==Order.BUY:
                    self.last_factor[order.stock_id] = exchange.get_factor(order.stock_id,start,end)
            return decision

    return CourseExchange, WholeLotDropout
