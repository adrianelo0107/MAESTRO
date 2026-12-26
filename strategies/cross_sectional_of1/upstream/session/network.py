"""Shared conditional prior and an analytic cross-stock Gaussian factor posterior."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from dataset import basis

K=8
H=48

def average(v,w):
    return (v*w).sum(-1)/w.sum(-1).clamp_min(1)

class SessionFactorVAE(nn.Module):
    def __init__(self,width,coef):
        super().__init__()
        self.anchor=nn.Linear(2*width,2,bias=False)
        self.anchor.weight.data.copy_(coef.T)
        self.features=nn.Sequential(nn.Linear(2*width,H),nn.LayerNorm(H),nn.SiLU(),
                                    nn.Linear(H,H),nn.LayerNorm(H),nn.SiLU())
        self.portfolios=nn.Linear(H,K)
        self.port_value=nn.Linear(H,12)
        self.prior=nn.Sequential(nn.Linear(24+12,32),nn.SiLU(),nn.Linear(32,2))
        self.exposure=nn.Linear(H,2*K)
        self.alpha=nn.Linear(H,2)
        self.noise=nn.Linear(H,2)
        self.factor_intercept=nn.Parameter(torch.zeros(K))
        nn.init.zeros_(self.alpha.weight)
        nn.init.zeros_(self.alpha.bias)
        nn.init.zeros_(self.prior[-1].weight)
        nn.init.zeros_(self.prior[-1].bias)

    def distribution(self,x,market,weight):
        phi=basis(x)
        e=self.features(phi)
        a=self.portfolios(e).transpose(1,2)
        logweight=weight.clamp_min(1e-10).log().unsqueeze(1)
        pos=(a+logweight).masked_fill(weight[:,None,:]==0,-1e6).softmax(-1)
        neg=(-a+logweight).masked_fill(weight[:,None,:]==0,-1e6).softmax(-1)
        values=self.port_value(e)
        state=torch.cat((pos@values,neg@values,market[:,None,:].expand(-1,K,-1)),dim=-1)
        raw=self.prior(state)
        price=raw[:,:,0]+self.factor_intercept
        sd=F.softplus(raw[:,:,1])+.05
        b=self.exposure(e).unflatten(-1,(2,K))
        w=(weight/weight.sum(-1,keepdim=True).clamp_min(1))[:,:,None,None]
        b=b-(b*w).sum(1,keepdim=True)
        b=1.5*torch.tanh(b)/math.sqrt(K)
        mu=self.anchor(phi)+self.alpha(e)+(b*price[:,None,None,:]).sum(-1)
        return mu,b*sd[:,None,None,:],.18+F.softplus(self.noise(e))
    
    def forward(self,x,market,weight):
        mu,_,_=self.distribution(x,market,weight)
        return mu.sum(-1)

    def objective(self,x,market,weight,target,arm):
        mu,b,noise=self.distribution(x,market,weight)
        mask=(target[:,:,0]>0)&(weight>0)
        w=weight*mask
        # Same equal-date, 75:25 universe/CSI loss in all arms.
        cs=w*(x[:,:,51]>.5)
        eff=.75*w/w.sum(1,keepdim=True).clamp_min(1)+.25*cs/cs.sum(1,keepdim=True).clamp_min(1)
        eff=eff/eff.sum(1,keepdim=True).clamp_min(1e-6)
        y=target[:,:,1:]
        err=y-mu
        ordinary=(err.sum(-1).square()*eff).sum(1).mean()
        if arm=="univariate":
            return ordinary
        # Univariate control sees only total rank. The two-leg control sees the same
        # realized credits as the generative model and learns both conditional variances.
        variance=noise.square()+b.square().sum(-1)
        independent=.5*(variance.log()+err.square()/variance)
        diag=(independent.mean(-1)*eff).sum(1).mean()
        if arm=="two_leg":
            return .45*ordinary+.55*diag
        # Analytic variational posterior, fit with one disjoint stock subset and
        # predict labels in the other. Posterior evidence weights count actual stocks.
        original=torch.arange(x.size(1),device=x.device)
        # Random selections arrive in a uniformly shuffled order inside each sampling
        # stratum. Alternate inside both strata, including the extra CSI sample.
        half=(original%2).bool()
        inv=noise.square().reciprocal()
        prior=torch.eye(K,device=x.device)[None]
        terms=[]
        for src in (half,~half):
            ws=(mask&src).float()
            weighted=b*(inv*ws[:,:,None])[:,:,:,None]
            flat=b.flatten(1,2)
            gram=prior+weighted.flatten(1,2).transpose(1,2)@flat
            cross=weighted.flatten(1,2).transpose(1,2)@err.flatten(1,2)[:,:,None]
            chol=torch.linalg.cholesky(gram)
            post=torch.cholesky_solve(cross,chol)[:, :, 0]
            bm=b.flatten(1,2)
            pv=torch.linalg.solve_triangular(chol,bm.transpose(1,2),upper=False).square().sum(1).reshape_as(noise)
            ev=(err-(b*post[:,None,None,:]).sum(-1))
            v=noise.square()+pv
            val=.5*(v.log()+ev.square()/v)
            receiver=eff*(~src)
            terms.append(average(val.mean(-1),receiver).mean())
        return .45*ordinary+.15*diag+.40*(terms[0]+terms[1])/2
