"""Verify single-date upstream portfolio mapping and the paper implementation with real inputs."""

import numpy as np
import torch
from model import FactorVAE
from panel import Panel

for device in ["cpu", "cuda"]:
    torch.manual_seed(18)
    panel = Panel(device=device)
    days = panel.days["train"][[20, -1]]
    model = FactorVAE().to(device)
    x, mask, y = panel.batch(days, with_labels=True)
    with torch.no_grad():
        e = model.encode_history(x)
        ok = mask & torch.isfinite(y)
        mq, sq = model.posterior(e, y, ok)
        for i in range(2):
            m, s = model.factor_encoder(e[i, ok[i]], y[i, ok[i]])
            torch.testing.assert_close(m, mq[i], atol=5e-5, rtol=1e-4)
            torch.testing.assert_close(s + 1e-4, sq[i], atol=5e-5, rtol=1e-4)
        mu, sd = model(x, mask)
        assert torch.isfinite(mu[mask]).all() and (sd[mask] > 0).all()
        for i in range(2):
            solo = model(x[i : i + 1, mask[i]], mask[i : i + 1, mask[i]])
            torch.testing.assert_close(solo[0][0], mu[i, mask[i]], atol=5e-5, rtol=1e-4)
        model.posterior(e, 3 * y + 1, ok)
        torch.testing.assert_close(model(x, mask)[0], mu)
    loss, nll, kl = model.objective(x, mask, y, 0.01)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    print(device, "samples", ok.sum(1).tolist(), "NLL", float(nll), "KL", float(kl), flush=True)
    del panel, model, x, mask, y, e, mu, sd, loss, nll, kl
