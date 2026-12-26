"""FactorVAE, Duan et al. (AAAI 2022), equations 4–19. B indexes independent dates."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from upstream.module import AlphaLayer, BetaLayer, FactorEncoder


class FactorVAE(nn.Module):
    def __init__(self, features=20, hidden=32, factors=8, portfolios=32):
        super().__init__()
        self.hidden = hidden
        self.factors = factors
        self.project = nn.Linear(features, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.factor_encoder = FactorEncoder(factors, portfolios, hidden)
        self.key = nn.Linear(hidden, factors * hidden, bias=False)
        self.value = nn.Linear(hidden, factors * hidden, bias=False)
        self.query = nn.Parameter(torch.randn(factors, hidden) / math.sqrt(hidden))
        self.prior_hidden = nn.Linear(hidden, hidden)
        self.prior_params = nn.Linear(hidden, 2)
        self.alpha = AlphaLayer(hidden)
        self.beta = BetaLayer(hidden, factors)

    @staticmethod
    def scale(logit):
        return F.softplus(logit) + 1e-4

    def encode_history(self, x):
        batch, stocks, steps, _ = x.shape
        projected = F.leaky_relu(self.project(x), negative_slope=0.01)
        _, state = self.gru(projected.reshape(batch * stocks, steps, self.hidden))
        return state[-1].reshape(batch, stocks, self.hidden)

    def posterior(self, e, y, observed):
        # Each of the M portfolios sums to one over the observed stocks on that date.
        logits = self.factor_encoder.linear(e).masked_fill(~observed.unsqueeze(-1), -torch.inf)
        weights = logits.softmax(dim=1)
        returns = (weights * y.masked_fill(~observed, 0).unsqueeze(-1)).sum(dim=1)
        mean = self.factor_encoder.linear_mu(returns)
        raw_scale = self.factor_encoder.linear_sigma(returns)
        return mean, self.scale(raw_scale)

    def prior(self, e, eligible):
        shape = (*e.shape[:2], self.factors, self.hidden)
        keys = F.normalize(self.key(e).reshape(shape), dim=-1, eps=1e-8)
        values = self.value(e).reshape(shape)
        query = F.normalize(self.query, dim=-1, eps=1e-8)
        positive = (keys * query).sum(-1).relu() * eligible.unsqueeze(-1)
        total = positive.sum(1, keepdim=True)
        uniform = eligible.unsqueeze(-1) / eligible.sum(1)[:, None, None].clamp_min(1)
        weights = torch.where(total > 0, positive / total.clamp_min(1e-12), uniform)
        market = (weights.unsqueeze(-1) * values).sum(1)
        mean, raw_scale = self.prior_params(F.leaky_relu(self.prior_hidden(market), 0.01)).unbind(-1)
        return mean, self.scale(raw_scale)

    def exposures(self, e):
        alpha, sd = self.alpha(e)
        return alpha.squeeze(-1), sd.squeeze(-1) + 1e-4, self.beta(e)

    @staticmethod
    def decode(exposures, factor):
        alpha, alpha_sd, beta = exposures
        mu, sd = factor
        mean = alpha + (beta * mu.unsqueeze(1)).sum(-1)
        variance = alpha_sd.square() + (beta * sd.unsqueeze(1)).square().sum(-1)
        return mean, variance.sqrt()

    def forward(self, x, eligible):
        """Predict return mean and standard deviation from history alone."""
        e = self.encode_history(x)
        return self.decode(self.exposures(e), self.prior(e, eligible))

    def objective(self, x, eligible, y, gamma):
        e = self.encode_history(x)
        observed = eligible & torch.isfinite(y)
        mq, sq = self.posterior(e, y, observed)
        mp, sp = self.prior(e, eligible)
        alpha, alpha_sd, beta = self.exposures(e)
        posterior_mean = alpha + (beta * mq.unsqueeze(1)).sum(-1)
        # Exact E_q[-log p(y|x,z)] for a linear Gaussian decoder, eqs. 3, 10–12, 17.
        error = (y.masked_fill(~observed, 0) - posterior_mean).square() + (
            beta * sq.unsqueeze(1)
        ).square().sum(-1)
        nll = 0.5 * (math.log(2 * math.pi) + 2 * alpha_sd.log() + error / alpha_sd.square())
        nll = (nll.masked_fill(~observed, 0).sum(1) / observed.sum(1)).mean()
        kl = (
            (sp.log() - sq.log() + 0.5 * ((sq / sp).square() + ((mq - mp) / sp).square() - 1))
            .sum(-1)
            .mean()
        )
        return nll + gamma * kl, nll, kl
