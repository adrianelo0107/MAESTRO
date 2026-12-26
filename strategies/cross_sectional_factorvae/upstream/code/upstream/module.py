"""MAESTRO's small PyTorch adapters for the FactorVAE replication.

The parameter names match the checkpoints consumed by the research model.
See Duan et al., AAAI 2022, https://ojs.aaai.org/index.php/AAAI/article/view/20369.
"""
import torch
from torch import nn
from torch.nn import functional as F


class FactorEncoder(nn.Module):
    def __init__(self, factors, portfolios, hidden):
        super().__init__()
        self.linear = nn.Linear(hidden, portfolios)
        self.linear_mu = nn.Linear(portfolios, factors)
        self.linear_sigma = nn.Linear(portfolios, factors)

    def forward(self, history, realized):
        weights = self.linear(history).softmax(dim=0)
        returns = torch.einsum("np,n->p", weights, realized.reshape(-1))
        return self.linear_mu(returns), F.softplus(self.linear_sigma(returns))


class AlphaLayer(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.linear1 = nn.Linear(hidden, hidden)
        self.mu_layer = nn.Linear(hidden, 1)
        self.sigma_layer = nn.Linear(hidden, 1)

    def forward(self, history):
        representation = F.leaky_relu(self.linear1(history))
        return self.mu_layer(representation), F.softplus(self.sigma_layer(representation))


class BetaLayer(nn.Module):
    def __init__(self, hidden, factors):
        super().__init__()
        self.linear1 = nn.Linear(hidden, factors)

    def forward(self, history):
        return self.linear1(history)
