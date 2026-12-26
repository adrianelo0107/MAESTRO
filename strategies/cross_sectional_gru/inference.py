"""Portable inference for the trained financial GRU."""
import numpy as np


def normalized_windows(values, model):
    if values.shape[1:] != (int(model["lookback"]),5):
        raise ValueError("Expected 60 sessions in high/open/low/close/volume order")
    valid = (np.isfinite(values) & (values>0)).all(axis=-1)
    keep = valid[:, -1] & (valid.sum(axis=1)>=48)
    x = np.array(values[keep], dtype=np.float32,copy=True)
    x[~valid[keep]] = np.nan
    x[:,:,:4] /= x[:,-1,3].copy()[:,None,None]
    x[:,:,4] /= np.nanmean(x[:,:,4],axis=1,dtype=np.float64).astype(np.float32)[:,None]
    return keep, np.nan_to_num(np.clip(x,*model["scaler"]))


def gru_state(x, model, prefix="gru."):
    for layer in range(2):
        suffix = f"_l{layer}"
        encoded = x @ model[prefix+"weight_ih"+suffix].T + model[prefix+"bias_ih"+suffix]
        weight, bias = model[prefix+"weight_hh"+suffix], model[prefix+"bias_hh"+suffix]
        h = np.zeros((len(x),weight.shape[1]), np.float32)
        recurrent = []
        for step in range(x.shape[1]):
            ir, iz, inn = np.split(encoded[:,step],3,axis=-1)
            hr, hz, hn = np.split(h @ weight.T+bias,3,axis=-1)
            r = 1/(1+np.exp(-np.clip(ir+hr,-80,80)))
            z = 1/(1+np.exp(-np.clip(iz+hz,-80,80)))
            n = np.tanh(inn + r*hn)
            h = n + z*(h-n)
            recurrent.append(h)
        x = np.stack(recurrent,axis=1)
    return h


def predict_windows(values, model):
    """Portable PyTorch-compatible GRU inference for one stock batch."""
    keep, x = normalized_windows(values, model)
    if not len(x):
        return keep, np.empty((0,len(model["horizons"])),np.float32)
    h = gru_state(x, model)
    return keep, h @ model["head.weight"].T + model["head.bias"]
