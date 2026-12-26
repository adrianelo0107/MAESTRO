"""Check full-market graph propagation, input chunk boundaries and industry timing."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from backtest import ModelConfig, make_model
from factor_inference import normalized_windows, score_market
from industry import Industry


class GraphTests(unittest.TestCase):
    def test_portable_full_graph_matches_torch_and_is_independent_of_chunk_size(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"events.csv"
            path.write_text("symbol,available,sector\n000001,2024-01-01,100\n000003,2024-01-01,100\n000002,2024-01-01,200\n000001,2024-04-02,200\n")
            industry=Industry(path)
            stocks=np.array(["000001","000002","000003","000004"])
            actual=industry.panel(np.array(["2024-04-01","2024-04-02"]),stocks)
            np.testing.assert_equal(actual,[[0,1,0,-1],[1,1,0,-1]])
            torch.manual_seed(0)
            model=make_model(ModelConfig(input_dim=5,prior_factors=2),4).eval()
            weights={k:v.detach().numpy() for k,v in model.state_dict().items()}
            weights.update(lookback=60,industry_codes=np.array(industry.codes),scaler=np.array([[0]*5,[10]*5],np.float32))
            values=np.random.default_rng(0).uniform(1,4,(4,60,5)).astype(np.float32)
            beta=np.array([[1,0],[0,1],[1,0],[0,0]],np.float32)
            _,x=normalized_windows(values,weights)
            with torch.no_grad():
                ref=model.predict(torch.from_numpy(x),torch.from_numpy(beta)).numpy()
            for size in (1,2,4):
                blocks=[(stocks[i:i+size],values[i:i+size]) for i in range(0,4,size)]
                _,scores,_=score_market(blocks,weights,"2024-04-01",industry)
                np.testing.assert_allclose(scores,ref,atol=2e-6)
            _,subset,_=score_market([(stocks[:2],values[:2])],weights,"2024-04-01",industry)
            self.assertGreater(np.max(abs(subset-ref[:2])),1e-5)


if __name__=="__main__":
    unittest.main()
