"""History-only inference for the original FactorGCL modules, with no PyTorch dependency."""
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .industry import ROOT, Industry
    from ..cross_sectional_gru.inference import gru_state, normalized_windows
else:
    import sys
    from industry import ROOT, Industry
    sys.path.insert(0,str(ROOT.parent/"cross_sectional_gru"))
    from inference import gru_state, normalized_windows


def load_year(signal_date):
    year=int(str(signal_date)[:4])
    folder=ROOT/"models"/str(year)
    if not (folder/"complete.json").exists():
        raise ValueError(f"No FactorGCL weights for signal year {year}")
    info=json.loads((folder/"complete.json").read_text())
    weights=folder/"weights.npz"
    if (info["year"]!=year or info["smoke"] or info["validation_last_label"]>=str(signal_date)
            or hashlib.sha256(weights.read_bytes()).hexdigest()!=info["weights_sha256"]):
        raise ValueError("Invalid annual FactorGCL model")
    with np.load(weights,allow_pickle=False) as a:
        return dict(a)


def encode(values, model):
    keep,x=normalized_windows(values,model)
    if not len(x):
        return keep,np.empty((0,model["encoder.normalization.weight"].size),np.float32)
    h=gru_state(x,model,"encoder.gru.")
    prefix="encoder.normalization."
    h=(h-model[prefix+"running_mean"])/np.sqrt(model[prefix+"running_var"]+1e-5)
    return keep,h*model[prefix+"weight"]+model[prefix+"bias"]


def leaky(x):
    return np.where(x>=0,x,np.float32(0.01)*x)


def graph_conv(x,beta,weight):
    node=beta.sum(1)
    divisor=np.sqrt(np.where(node>0,node,1))
    inv=np.where(node>0,1/divisor,0)[:,None]
    edge=beta.sum(0)
    msg=(beta.T @ ((x @ weight)*inv))/np.where(edge>0,edge,1)[:,None]
    return leaky((beta @ msg)*inv)


def graph_scores(encoded, sectors, model):
    """Propagate once across all eligible names, including names outside the selection pool."""
    n=len(encoded)
    if n < 2 or len(sectors)!=n:
        raise ValueError("Incomplete full-market graph")
    beta=np.zeros((n,len(model["industry_codes"])),np.float32)
    known=np.flatnonzero(sectors>=0)
    beta[known,sectors[known]]=1
    prior=graph_conv(encoded,beta,model["prior.graph.weight"])
    residual=encoded-prior
    soft=1/(1+np.exp(-np.clip(residual @ model["hidden.prototypes"].T,-80,80)))
    hidden=graph_conv(residual,soft,model["hidden.graph.weight"])
    alpha=leaky((residual-hidden) @ model["alpha.mapping.0.weight"].T + model["alpha.mapping.0.bias"])
    return (model["output_bias"] + prior @ model["heads.prior.weight"].T
            + hidden @ model["heads.hidden.weight"].T + alpha @ model["heads.alpha.weight"].T)


def score_market(blocks, model, day, industry):
    if industry.codes!=model["industry_codes"].tolist():
        raise ValueError("Industry dictionary differs from annual weights")
    kept, embeddings=[],[]
    for symbols,values in blocks:
        keep,e=encode(values,model)
        if keep.any():
            kept.append(np.asarray(symbols)[keep])
            embeddings.append(e)
    if not kept:
        raise ValueError(f"No stocks with sufficient data for {day}")
    stocks=np.concatenate(kept)
    if len(np.unique(stocks))!=len(stocks):
        raise ValueError("Duplicate market graph nodes")
    sectors=industry.panel(np.asarray([str(day)]),stocks)[0]
    pred=graph_scores(np.concatenate(embeddings),sectors,model)
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite FactorGCL score")
    return stocks,pred,sectors
