import unittest
from types import SimpleNamespace

import numpy as np

from signals import ROOT
from portfolio_book import event_targets
from unified_optimizer import dual_scores,fit_weights,select_stocks,shrink_covariance


class UnifiedPortfolioTest(unittest.TestCase):
    def test_two_sources_count_overlapping_nomination_once(self):
        names=[f"{i:06d}" for i in range(60)]
        scores=dual_scores([names]*5,[names[0],names[-1]])
        self.assertEqual(len(scores),51)
        self.assertEqual(scores[names[0]],(1.,1.))
        self.assertEqual(scores[names[-1]],(0.,1.))

    def test_cost_keeps_an_incumbent_when_transfer_is_uneconomic(self):
        opening=np.array([.05,.03])
        lower=np.array([.01,.01])
        upper=np.array([.06,.06])
        # Add fixed positions so only the last eight percentage points can move.
        fixed=np.full(18,.05)
        lo,hi=np.r_[fixed,lower],np.r_[fixed,upper]
        initial=np.r_[fixed,opening]
        cov=np.eye(20)*.0001
        alpha=np.r_[np.zeros(19),.00008]
        free=fit_weights(alpha,cov,lo,hi,True)
        penalized=fit_weights(alpha,cov,lo,hi,True,opening=initial)
        self.assertGreater(free[-1],opening[-1]+.01)
        np.testing.assert_allclose(penalized,initial,atol=1e-8)

    def test_unattainable_dividend_weight_respects_single_name_cap(self):
        core=np.arange(30)<2
        weights=fit_weights(np.zeros(30),np.eye(30)*.001,np.full(30,.01),np.full(30,.06),
                            True,core=core,fraction=.35,opening=np.zeros(30))
        self.assertAlmostEqual(weights[core].sum(),.12)
        self.assertAlmostEqual(weights.sum(),.98)

    def test_diagonal_equal_alpha_reduces_to_inverse_variance(self):
        variances=np.linspace(.0003,.00045,30)
        weights=fit_weights(np.zeros(30),np.diag(variances),np.full(30,.01),np.full(30,.06),True)
        expected=.98*(1/variances)/(1/variances).sum()
        np.testing.assert_allclose(weights,expected,atol=1e-5)

    def test_suspended_outgoing_name_occupies_one_of_thirty_slots(self):
        held=[f"{i:06d}" for i in range(30)]
        new=[f"{i:06d}" for i in range(30,35)]
        quotes=dict.fromkeys(held+new,10.)
        account=SimpleNamespace(equity=1e6,positions={s:SimpleNamespace(quantity=3000,sellable_quantity=3000) for s in held})
        desired={"unified":dict.fromkeys(held[5:]+new,3000)}
        status=dict.fromkeys(quotes,(True,True))
        status[held[0]]=(False,False)
        _,actual,_=event_targets(desired,account,quotes,status,.98,{})
        self.assertEqual(len(actual),30)
        self.assertEqual(actual[held[0]],3000)
        self.assertEqual(len(set(actual)&set(new)),4)

    def test_sixth_rounded_exit_does_not_cancel_five_affordable_replacements(self):
        names=[f"{i:06d}" for i in range(35)]
        quotes=dict.fromkeys(names,10.)
        held={s:SimpleNamespace(quantity=100,sellable_quantity=100) for s in names[:30]}
        acc=SimpleNamespace(equity=1e6,positions=held)
        desired={"unified":dict.fromkeys(names[5:],100.)}
        desired["unified"][names[5]]=97.
        status=dict.fromkeys(names,(True,True))
        _,actual,_=event_targets(desired,acc,quotes,status,.98,{},retain_lots=True)
        self.assertEqual(set(actual),set(names[5:]))
        self.assertEqual(actual[names[5]],100)

    def test_disjoint_candidate_list_replaces_at_most_five(self):
        names=[f"{i:06d}" for i in range(70)]
        old=set(names[:30])
        approved=np.arange(70)>=30
        scores=approved.astype(float)
        chosen=select_stocks(names,approved,old,scores,np.eye(70)*.001,"markowitz")
        self.assertEqual(len(chosen),30)
        self.assertEqual(len(old-{names[i] for i in chosen}),5)

    def test_missing_history_has_positive_risk(self):
        returns=np.zeros((60,3));returns[:,0]=np.nan;returns[-1,0]=np.inf
        covariance=shrink_covariance(returns)
        self.assertGreaterEqual(covariance[0,0],.03**2)
        self.assertGreater(np.linalg.eigvalsh(covariance).min(),0)
