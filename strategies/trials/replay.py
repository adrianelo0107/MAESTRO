"""Generate dated decisions and replay them at the next close, including year boundaries."""
import numpy as np
import pandas as pd
import torch

from execution import CASH, UNIT, Ledger, allocations
from policy import trade_state
from prepare import GROUPS


@torch.no_grad()
def run(panel, start, end, models, mode, fixed=None, record=False):
    days = np.flatnonzero((panel.dates>=start)&(panel.dates<=end))
    dates = panel.dates[days]
    assert len(days)>1 and (np.diff(days)==1).all()
    signal_month = np.array([d[:7] for d in dates])
    anchors = days[np.r_[True,signal_month[1:]!=signal_month[:-1]]]
    groups = np.arange(GROUPS)
    pairs = {}
    for a in anchors:
        if fixed is None:
            pool = panel.candidates[a]
            net = models[int(panel.dates[a][:4])]
            idx,*_ = net.pairs(panel.windows(np.full(GROUPS,a),pool),True)
            pairs[a] = np.take_along_axis(pool,idx,axis=1)
        else:
            pairs[a] = fixed[a][0]
    # The union only compresses ledger columns; each decision uses its own dated pool.
    cols = np.unique(np.concatenate(list(pairs.values())))
    cap = CASH/GROUPS
    wallet = Ledger(GROUPS,len(cols),cap,allow_short=mode=="ls")
    weights = np.zeros_like(wallet.old_price)
    prev = np.zeros(GROUPS, int)
    keep = {}
    nav,orders,signals = [],[],[]
    for t,d in enumerate(days):
        before = wallet.mark(panel.raw[d,cols],panel.rel[d,cols])
        # Raw cents and adjusted returns settle a small difference in cash, as in
        # the GRU book. The five sleeves belong to one funded course account.
        transfer = 0.
        if mode!="ls" and wallet.cash.min()<0.:
            deficit = np.maximum(-wallet.cash,0.)
            liquid = np.maximum(wallet.cash,0.)
            transfer = deficit.sum()
            if transfer > liquid.sum():
                raise ArithmeticError("Insufficient consolidated cash after marking")
            wallet.cash += deficit - liquid*(transfer/liquid.sum())
        if d == days[-1]:
            weights.fill(0.)
        delta,fee,turn,denied = wallet.trade(weights,panel.buy[d,cols],panel.sell[d,cols])
        eq = wallet.equity()
        book = wallet.qty*wallet.old_price
        nav.append(dict(date=panel.dates[d],nav=eq.sum()/CASH,fee=fee.sum(),traded=turn.sum(),
                        turnover=turn.sum()/before.sum(),blocked=int(denied.sum()),
                        long_value=np.maximum(book,0).sum(),short_value=-np.minimum(book,0).sum(),
                        stale_value=abs(book[:,~panel.observed[d,cols]]).sum(),cash=wallet.cash.sum(),
                        internal_cash_transfer=transfer))
        if record:
            for g,j in zip(*np.nonzero(delta)):
                orders.append((panel.dates[d],g,panel.stocks[cols[j]],int(delta[g,j]*UNIT),
                               wallet.old_price[g,j]/UNIT))
        if d == days[-1]:
            continue
        if d in pairs:
            legs = pairs[d]
            local = np.searchsorted(cols,legs)
            first = panel.adjusted[d,legs]
            memory = None
            prev = np.zeros(GROUPS,int)
            net = models[int(panel.dates[d][:4])] if fixed is None else None
        if fixed is None:
            state,prev = trade_state(panel.adjusted[d,legs],first,eq,
                                      wallet.qty[groups[:,None],local],prev,cap)
            action,memory,*_ = net.action(state,memory,True)
        else:
            other_legs,action = fixed[d]
            np.testing.assert_array_equal(legs,other_legs)
        keep[d] = legs,action
        weights.fill(0.)
        weights[groups[:,None],local] = allocations(action,mode)
        if record:
            for g in groups:
                signals.append((panel.dates[d],panel.dates[d+1],g,*panel.stocks[legs[g]],int(action[g])))
    return (pd.DataFrame(nav),keep,pd.DataFrame(orders,columns=["date","group","stock","shares","price"]),
            pd.DataFrame(signals,columns=["signal","next_close","group","A","B","action"]))


def stats(frame):
    nav = frame.nav.to_numpy()
    ret = nav[1:]/nav[:-1]-1
    return dict(CR=nav[-1]/nav[0]-1, AR=(nav[-1]/nav[0])**(252/len(ret))-1,
                SR=np.sqrt(252)*ret.mean()/ret.std(ddof=1) if ret.std()>1e-12 else 0.,
                MDD=(1-nav/np.maximum.accumulate(nav)).max())
