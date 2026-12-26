"""PyTorch implementation of the two TRIALS actor-critics for daily A shares."""
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from execution import CASH, Ledger, allocations
from prepare import GROUPS, LOOKBACK


class Panel:
    def __init__(self, directory):
        for name in ("dates","stocks","candidates","features","adjusted","raw","rel",
                     "observed","buy","sell"):
            setattr(self,name,np.load(directory/f"{name}.npy", mmap_mode="r"))

    def windows(self, days, pool):
        t = days[:, None, None] + np.arange(1-LOOKBACK,1)[None,None,:]
        window = self.features[t,pool[:,:,None]]
        # Relative price paths and relative log volume use only formation history.
        window = window - window[:,:,:1,:]
        return window


class Trials(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.encoder = nn.GRU(3, hidden, batch_first=True, bidirectional=True)
        self.temporal = nn.Sequential(nn.Linear(4*hidden,hidden),nn.LeakyReLU(),nn.LayerNorm(hidden))
        self.selector_value = nn.Linear(hidden,1)
        self.trader = nn.LSTMCell(8, hidden)
        self.actor = nn.Linear(hidden,3)
        self.value = nn.Linear(hidden,1)
        self.hidden = hidden

    @property
    def device(self):
        return next(self.parameters()).device

    def tensor(self, array):
        return torch.as_tensor(array,device=self.device,dtype=torch.float32)

    def pairs(self, windows, greedy):
        b,n,t,f = windows.shape
        output,_ = self.encoder(self.tensor(windows).reshape(b*n,t,f))
        present, history = output[:,-1:],output[:,:-1]
        scores = (present @ history.transpose(1,2)) / np.sqrt(2*self.hidden)
        emb = self.temporal(torch.cat([present,scores@history],dim=-1)).reshape(b,n,-1)
        # Upstream ParallelSelection uses dot products on the strict upper triangle.
        i,j = torch.triu_indices(n,n,offset=1,device=self.device)
        logits = (emb @ emb.transpose(1,2))[:,i,j]
        dist = Categorical(logits=logits)
        selection = logits.argmax(1) if greedy else dist.sample()
        pair = torch.stack([i[selection],j[selection]],dim=1).cpu().numpy()
        return pair,dist.log_prob(selection),self.selector_value(emb.mean(1)).flatten(),dist.entropy()

    def action(self, state, memory, greedy):
        h,c = self.trader(self.tensor(state), memory)
        logits = self.actor(h)
        dist = Categorical(logits=logits)
        choice = logits.argmax(1) if greedy else dist.sample()
        return choice.cpu().numpy(),(h,c),dist.log_prob(choice),self.value(h).flatten(),dist.entropy()


def trade_state(prices, base, nav, qty, previous, capital):
    position = np.where((qty[:,0]>0)|(qty[:,1]<0),1,
                        np.where((qty[:,1]>0)|(qty[:,0]<0),2,0))
    rel = np.log(np.maximum(prices / base, 1e-8))
    holding = (position!=0)&(position==previous)
    return np.column_stack([rel,nav/capital,np.eye(3)[position],np.eye(2)[holding.astype(int)]]),position


def batch_update(net, opt, panel, days, groups, mode):
    pool = panel.candidates[days,groups]
    idx, pair_log, pair_value, pair_entropy = net.pairs(panel.windows(days,pool),False)
    legs = np.take_along_axis(pool,idx,axis=1)
    b = len(days)
    cap = CASH/GROUPS
    wallet = Ledger(b,2,cap,allow_short=mode=="ls")
    first = panel.adjusted[days[:,None],legs]
    last_pos = np.zeros(b,int)
    memory = None
    log_probs, values, entropies, rewards = [], [], [], []
    def field(name,d):
        return getattr(panel,name)[d[:,None],legs]
    wallet.mark(field("raw",days),field("rel",days))
    for k in range(LOOKBACK):
        signal = days+k
        fill = signal+1
        state,last_pos = trade_state(field("adjusted",signal), first,wallet.equity(),wallet.qty,last_pos,cap)
        act,memory,logp,val,ent = net.action(state,memory,False)
        before = wallet.mark(field("raw",fill),field("rel",fill))
        wallet.trade(allocations(act,mode),field("buy",fill),field("sell",fill))
        next_equity = wallet.equity() + (wallet.qty*wallet.old_price*(field("rel",fill+1)-1)).sum(1)
        if k == LOOKBACK-1:
            wallet.mark(field("raw",fill+1),field("rel",fill+1))
            wallet.trade(np.zeros((b,2)),field("buy",fill+1),field("sell",fill+1))
            next_equity = wallet.equity()
        rewards.append(np.log(next_equity/before))
        log_probs.append(logp)
        values.append(val)
        entropies.append(ent)
    reward = net.tensor(np.stack(rewards)) * 100
    target = torch.zeros_like(reward[0])
    returns = []
    for r in reversed(reward):
        target = r + .98*target
        returns.append(target)
    returns = torch.stack(returns[::-1])
    low_adv = returns - torch.stack(values)
    high_adv = reward.sum(0) - pair_value
    def actor_loss(lp,adv):
        normalized = (adv.detach()-adv.detach().mean())/(adv.detach().std()+1e-5)
        return -(lp*normalized).mean()
    loss = (actor_loss(pair_log,high_adv) + actor_loss(torch.stack(log_probs),low_adv)
            + .25*(F.smooth_l1_loss(pair_value,reward.sum(0))+
                   F.smooth_l1_loss(torch.stack(values),returns))
            - .015*(pair_entropy.mean()+torch.stack(entropies).mean()))
    opt.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()),float(reward.sum(0).mean())
