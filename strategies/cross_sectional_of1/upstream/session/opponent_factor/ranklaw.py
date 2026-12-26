"""Expected win against a historical investable universe under a common factor draw."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from filter import CENTERS,CUT

class RankLaw(nn.Module):
    def __init__(self,coef):
        super().__init__()
        self.register_buffer("coef",coef)
        self.register_buffer("grid",torch.from_numpy(CENTERS.copy()))
        self.register_buffer("cut",torch.from_numpy(CUT.copy()))
        self.rep=nn.Sequential(nn.Linear(coef.size(1)+40,96),nn.LayerNorm(96),nn.SiLU(),
                               nn.Linear(96,64),nn.LayerNorm(64),nn.SiLU())
        self.risk=nn.Linear(64,9)
        self.density=nn.Linear(64,len(CENTERS))
        self.interaction=nn.Linear(64,8)
        self.state=nn.Parameter(torch.randn(8,4,len(CENTERS))*.01)
        self.point=nn.Linear(64,2)
        self.price=nn.Parameter(torch.full((2,),.25))
        for layer in (self.risk,self.density,self.point):
            nn.init.zeros_(layer.weight);nn.init.zeros_(layer.bias)

    def transport(self,res,shift,spread):
        # Evaluate the interpolated residual CDF at the inverse-transformed price cutpoints.
        knots=torch.cat([self.grid[:1]-25,self.cut,self.grid[-1:]+25])
        x=((self.cut-shift[:,:,:,None])/spread[:,:,:,None]).clamp(knots[0],knots[-1]).contiguous()
        hi=torch.searchsorted(knots,x).clamp(1,len(knots)-1)
        lo=hi-1
        frac=(x-knots[lo])/(knots[hi]-knots[lo])
        cdf=torch.cat([torch.zeros_like(res[:,:,:1]),res.cumsum(-1)],-1)[:,:,None,:].expand(-1,-1,x.size(2),-1)
        below=torch.lerp(cdf.gather(-1,lo),cdf.gather(-1,hi),frac)
        bounds=torch.cat([torch.zeros_like(below[:,:,:,:1]),below,torch.ones_like(below[:,:,:,:1])],-1)
        return bounds.diff(dim=-1).clamp_min(0)

    @staticmethod
    def score(probs,pi,weights,coupled):
        if not coupled:
            probs=(probs*pi[:,:,:,None]).sum(2,keepdim=True)
            pi=torch.ones_like(pi[:,:,:1])
        # Group probability measure per state. Mid-CDF implements a half win for a return tie.
        pool=torch.einsum("bnfc,bng->bgfc",probs,weights)
        pool=pool/weights.sum(1)[:,:,None,None].clamp_min(1e-6)
        middle=pool.cumsum(-1)-.5*pool
        return math.sqrt(12)*(torch.einsum("bnfc,bgfc,bnf->bng",probs,middle,pi)-.5)

    def visible(self,b,arm):
        a=b["a"];u=self.rep(torch.cat([a,b["h"].clamp(-8,8)],-1))
        mod=self.risk(u)
        beta=b["beta"]+.5*mod[:,:,0:7].tanh()
        mean=(b["f"]*beta[:,:,None]).sum(-1)+mod[:,:,7:8]
        width=(.5*mod[:,:,8:9].tanh()).exp()
        prior=self.transport(b["res"],mean,width)
        logits=(prior+.002).log()+self.density(u)[:,:,None,:]+torch.einsum("bnk,kfc->bnfc",self.interaction(u).tanh(),self.state)
        lp=logits.log_softmax(-1)
        w=torch.stack([b["w"],b["w"]*b["mem"]],-1)
        q=self.score(lp.exp(),b["pi"],w,arm!="independent")
        independ=self.score(lp.exp(),b["pi"],w,False)
        anchor=a@self.coef.T
        loc=anchor+self.point(u)
        if arm=="point":
            # A full-capacity historical regressor may use all covariance/price histories, without outcome-law constraints.
            pred=loc+self.price*(self.interaction(u)[:,:,:2])
        else:
            pred=loc+self.price*q
        return anchor,pred,loc+self.price*independ,q,lp

    def loss(self,b,arm):
        anchor,p,indep,q,lp=self.visible(b,arm)
        w=b["w"]*b["y"].isfinite();mem=w*b["mem"]
        wa=w/w.sum(1,keepdim=True).clamp_min(1)
        wc=mem/mem.sum(1,keepdim=True).clamp_min(1)
        y=b["y"].nan_to_num();other=b["yc"].nan_to_num()
        def supervise(mu):
            return (.7*wa*(mu[:,:,0]-y).square()+.3*(.5*wa+.5*wc)*(mu[:,:,1]-other).square()).sum(1).mean()
        first=supervise(p)
        if arm=="point":return first
        rr=torch.arange(len(y),device=y.device)[:,None];ii=torch.arange(y.size(1),device=y.device)[None,:]
        state=b["z"][rr,b["fold"]]
        bins=torch.bucketize(100*torch.log1p((b["ret"].nan_to_num()/100).clamp_min(-.999)),self.cut)
        nll=-lp[rr,ii,state,bins]
        return first+.16*supervise(q)+.16*((.7*wa+.3*wc)*nll).sum(1).mean()
