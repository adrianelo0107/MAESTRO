"""Close auction ledger shared by both policies and every account replay."""
import numpy as np


CASH = 1_000_000.
UNIT = 100
BUY_FEE = 0.00025
SELL_FEE = 0.00075


class Ledger:
    """Rows are independent accounts. All quantities are signed integer lots."""

    def __init__(self, rows, names, capital, allow_short=False):
        self.allow_short = allow_short
        self.cash = np.full(rows, float(capital))
        self.qty = np.zeros((rows, names), dtype=np.int64)
        self.old_price = np.zeros((rows, names))
        self.last_target = np.zeros_like(self.old_price)
        self.pending = np.zeros(rows, bool)

    def mark(self, raw, relative):
        price = np.broadcast_to(np.nan_to_num(raw,nan=0.).astype(float)*UNIT,self.qty.shape)
        pnl = (self.qty * self.old_price * (relative.astype(float)-1)).sum(1)
        old_equity = self.equity()
        self.cash += (self.qty * (self.old_price * relative-price)).sum(1)
        self.old_price = price
        nav = self.equity()
        np.testing.assert_allclose(nav, old_equity+pnl, atol=1e-5)
        return nav

    def equity(self):
        return self.cash + (self.qty * self.old_price).sum(1)

    def trade(self, weights, buy, sell):
        """One net change per stock per close. Cover/exit before opening risk."""
        price = self.old_price
        before = self.equity()
        if not self.allow_short and (weights < 0).any():
            raise ValueError("Negative weight in long-only account")
        active = np.any(weights != self.last_target, axis=1) | self.pending
        target = np.sign(weights) * np.floor(
            np.abs(weights) * before[:, None] / (1 + SELL_FEE)
            / np.where(price > 0, price, np.inf))
        target = np.where(active[:, None], target, self.qty).astype(np.int64)
        original = self.qty.copy()
        # First reduce every existing position that would shrink or switch sign.
        same = np.sign(target) == np.sign(original)
        retained = np.where(same, np.sign(original)*np.minimum(abs(target),abs(original)), 0)
        close_delta = retained - original
        allowed_close = np.where(close_delta > 0, buy, sell)
        closed = np.where(allowed_close, close_delta, 0)
        qty = original + closed
        want = target-qty
        # If an exit was blocked, a new position in that name cannot be opened.
        increase = np.where((closed == close_delta) & np.where(want > 0,buy,sell), want, 0)
        room = np.maximum(0., before - (abs(qty)*price).sum(1)
                          - (abs(closed)*price*SELL_FEE).sum(1))
        required = (abs(increase)*price*(1+SELL_FEE)).sum(1)
        scale = np.minimum(1., room / np.maximum(required, 1.e-12))
        opened = (np.sign(increase)*np.floor(abs(increase)*scale[:,None]+1.e-10)).astype(np.int64)
        delta = closed+opened
        value = delta*price
        fee = (np.maximum(value,0)*BUY_FEE + np.maximum(-value,0)*SELL_FEE).sum(1)
        self.cash -= value.sum(1)+fee
        self.qty += delta
        denied = ((closed != close_delta) | ((want != 0) & (closed == close_delta)
                  & ~np.where(want > 0,buy,sell)))
        self.pending = np.any(denied,axis=1)
        self.last_target = weights.copy()
        np.testing.assert_allclose(self.equity(), before-fee, atol=1e-5)
        assert not ((delta > 0) & ~buy | (delta < 0) & ~sell).any()
        if not self.allow_short and ((self.qty < 0).any() or (self.cash < -1e-5).any()):
            raise ArithmeticError("Invalid long-only account")
        return delta, fee, abs(value).sum(1), denied.sum(1)


def allocations(action, mode):
    """0 = cash, 1 = long first, 2 = long second. Gross budget fixed ex ante."""
    sign = np.where(action == 1, 1., np.where(action == 2,-1.,0.))
    both = np.stack([sign,-sign],axis=1)
    if mode == "ls":
        return both*.5
    return np.maximum(both,0) * (.5 if mode == "half" else 1.)
