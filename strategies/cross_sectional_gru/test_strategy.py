import unittest

import numpy as np

from portfolio import invest_sleeve, performance, select_top, simulate
from windows import CFG, Windows


class StrategyTests(unittest.TestCase):
    def test_labels_use_next_close_and_calendar_endpoint(self):
        bars = np.full((75,2,7), 10., np.float32)
        bars[61,0,3] = 20
        bars[62,0,3] = 30
        bars[66,0,3] = 50
        panel = dict(stocks=np.array(["000001","600000"]), dates=np.arange(75).astype(str),bars=bars)
        data = Windows(panel,"all_a")
        _, raw = data.targets(60,np.array([0,1]))
        self.assertAlmostEqual(raw[0,0],.5)
        self.assertAlmostEqual(raw[0,1],1.5)
        data.traded[66,0] = False
        _, missing = data.targets(60,np.array([0,1]))
        self.assertTrue(np.isnan(missing[0,1]))
        self.assertTrue(data.eligible[60,0])

    def test_boundaries_and_membership(self):
        days = np.arange("2022-10-01","2024-02-01",dtype="datetime64[D]")
        bars = np.ones((len(days),2,7),np.float32)
        active = np.ones(bars.shape[:2],bool)
        active[:100,1] = False
        data = Windows(dict(bars=bars,stocks=np.array(["a","b"]),dates=days.astype(str),csi300=active),"csi300")
        self.assertFalse(data.eligible[99,1])
        self.assertTrue(data.eligible[100,1])
        for part in ("train","validation"):
            end = data.split(part)[-1]+1+max(CFG["horizons"])
            self.assertLessEqual(data.dates[end], CFG["splits"][part][1])

    def test_overlap_no_lookahead_and_exact_maturity(self):
        # H=2 means one half is invested on day 1, the other on day 2.
        dates = np.arange(6).astype(str)
        bars = np.ones((6,2,7))
        bars[:,:,5:]=np.nan
        bars[1:,0,3]=[10,10,20,20,20]
        bars[2:,1,3]=[1,1,2,2]
        score = np.array([[2,1],[1,2],[1,2],[2,1],[2,1],[2,1.]])
        curve, orders = simulate(dates,np.array(["A","B"]),bars,score,2,0,5,top_k=1,fee=0)
        np.testing.assert_allclose(curve.nav,[1,1,1,1.5,3,3])
        self.assertEqual(list(orders.stocks),["A","B","B"])
        self.assertEqual(list(orders.scheduled_exit),["3","4","5"])
        self.assertAlmostEqual(curve.cash.iloc[-1],3)

    def test_fee_on_net_orders_and_unfilled_slot(self):
        old=np.zeros(2)
        allowed=np.ones(2,bool)
        fee=.0005
        a,c,t,f,_,_=invest_sleeve(old,1.,np.array([0,1]),np.array([True,False]),allowed,2,fee)
        self.assertEqual(a[1],0.)
        self.assertAlmostEqual(a[0],1/(2+fee))
        self.assertAlmostEqual(c+a.sum()+f,1.)
        self.assertAlmostEqual(f,t*fee)
        same,c,t,_,_,_=invest_sleeve(a,c,np.array([0,1]),np.array([True,False]),allowed,2,fee)
        self.assertLess(t,1e-10)
        self.assertEqual(select_top(np.array([2.,2.,np.nan]),1).tolist(),[0])

    def test_optional_upper_limit_fill_respects_volume_and_lower_limit_exit(self):
        dates = np.arange(4).astype(str)
        stocks = np.array(["A", "B"])
        bars = np.ones((4, 2, 7))
        bars[:, :, 5:] = np.nan
        bars[1, :, 5] = 1.0  # Both names close at their upper limit.
        bars[1, 1, 4] = 0.0  # B has no volume.
        bars[2, 0, 6] = 1.0  # The day A matures, it closes at its lower limit.
        scores = np.array([[2., 1.], [np.nan, np.nan], [np.nan, np.nan], [np.nan, np.nan]])
        args = (dates, stocks, bars, scores, 1, 0, 3)
        blocked, _ = simulate(*args, top_k=2, fee=0.)
        filled, _ = simulate(*args, top_k=2, fee=0., fill_at_upper_limit=True)
        self.assertEqual(blocked.blocked_buys.iloc[1], 2)
        self.assertEqual(filled.blocked_buys.iloc[1], 1)
        self.assertAlmostEqual(filled.cash.iloc[1], .5)
        self.assertAlmostEqual(filled.overdue_value.iloc[2], .5)
        self.assertAlmostEqual(filled.cash.iloc[3], 1.)

    def test_suspension_delays_exit_and_keeps_mark(self):
        dates=np.arange(5).astype(str)
        bars=np.ones((5,2,7))
        bars[:,:,5:]=np.nan
        bars[2,0,:]=np.nan
        scores=np.array([[2,1],[1,2],[1,2],[1,2],[1,2.]])
        curve,_=simulate(dates,np.array(["A","B"]),bars,scores,1,0,4,1,0)
        self.assertAlmostEqual(curve.overdue_value.iloc[2],1.)
        self.assertAlmostEqual(curve.unquoted_value.iloc[2],1.)
        self.assertAlmostEqual(curve.overdue_value.iloc[3],0.)
        self.assertAlmostEqual(curve.nav.iloc[-1],1.)
        self.assertAlmostEqual(performance(curve)["MDD"],0.)


if __name__ == "__main__":
    unittest.main()

