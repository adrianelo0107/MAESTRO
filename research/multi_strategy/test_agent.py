from contextlib import chdir
import json
from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Box
import unittest
from unittest.mock import patch
import pandas as pd

from signals import master_candidates, packet_for, write_json
from agent import Agent, Plan, State, PLANNING_MESSAGE_PATH
from allocation import BJ, TEAM_BUDGETS, allocate, previous_sessions, read_performance, validate_dividend, validate_exposure, validate_signals, validate_targets
from portfolio_book import event_targets, of1_selection, propose, risk_cap, settle, target_shares, totals, validate_book
from stock_events import review_events
from performance import attribute
from close_book import closing_packet
from replay import ArchiveData, INITIALIZATION_PARAMETERS_PATH
from news import daily_news, RESOURCE
from arena_sdk.errors import DataClientError


class PortfolioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Synthetic fixtures keep the SDK tests independent of licensed market archives.
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.archive = Path(directory.name)
        (cls.archive/"universes").mkdir()
        (cls.archive/"results").mkdir()
        dates = pd.bdate_range("2026-08-03", "2026-11-04").strftime("%Y-%m-%d").tolist()
        (cls.archive/"universes/day.txt").write_text("\n".join(dates),encoding="utf-8")
        index = pd.DataFrame({"date":dates,"close":[3000 + i for i in range(len(dates))]})
        index.iloc[:0].to_csv(cls.archive/"results/csi300_close.csv",index=False)
        index.to_csv(cls.archive/"results/csi300_close_2026.csv",index=False)
        for module in ("signals", "replay"):
            override = patch(f"{module}.GRU", cls.archive)
            override.start()
            cls.addClassCleanup(override.stop)

    def test_master_alone_and_team_use_same_previous_session_candidates(self):
        day = date(2026,11,2)
        prior = "2026-10-30"
        rows = pd.DataFrame({"date":prior,"ticker":[f"SH{600000+i}" for i in range(60)],
                             "score":[i/60 for i in range(60)]})
        master = self.archive/"master.parquet"
        rows.to_parquet(master,index=False)
        for seed in range(42,47):
            rows.to_parquet(self.archive/f"signals_{seed}.parquet",index=False)
        kwargs = dict(include_gru=False,master_signals=master,of1_results=self.archive)
        solo = packet_for(str(day),include_of1=False,**kwargs)
        expected = rows.sort_values(["score","ticker"],ascending=[False,True]).ticker.str[2:].head(30).tolist()
        self.assertEqual(solo["signal_date"],prior)
        self.assertEqual(solo["rankings"],{"master":expected})
        ctx = Box(trading_date=day,data_cutoff=datetime(2026,11,2,tzinfo=BJ),data=ArchiveData(str(day)))
        with TemporaryDirectory() as folder,chdir(folder):
            write_json(Path(f"{day}.json"),dict(trade_date=str(day),signal_date=prior,monthly=True,
                                               low_vol=[],value=[],yesterday_up=[]))
            team = packet_for(str(day),dividend_dir=Path(folder),**kwargs)
            self.assertEqual(team["rankings"]["master"],expected)
            for packet,weight in ((solo,1.),(team,1/3)):
                write_json(Path(PLANNING_MESSAGE_PATH),packet)
                plan=Agent().prepare_daily(ctx)
                self.assertAlmostEqual(sum(plan.budgets.values()),1.)
                self.assertAlmostEqual(plan.budgets["master"],weight)
                self.assertEqual(plan.targets["master"],dict.fromkeys(expected,1/30))
            self.assertEqual(set(solo["enabled"]),{"master"})
            # A missing date must not reuse the most recent scores or apply today's scores.
            path=Path("scores.csv")
            rows.to_csv(path,index=False)
            self.assertEqual(master_candidates(path,prior),expected)
            with self.assertRaises(ValueError):
                master_candidates(path,str(day))
            pd.concat([rows,rows.iloc[:1]]).to_csv(path,index=False)
            with self.assertRaises(ValueError):
                master_candidates(path,prior)

    def test_three_sleeves_share_one_board_lot(self):
        stock = "600001"
        desired = {"of1.42":{stock:35.}, "dividend":{stock:25.}, "master":{stock:40.}}
        account = Box(equity=100000.,positions={})
        reference = {stock:12.}
        permission = {stock:(True,True)}
        claims,target,_ = event_targets(desired,account,reference,permission,.98,{})
        self.assertEqual(target,{stock:100})
        book = settle({},claims,target)
        validate_book(book,date(2026,11,2),target)
        self.assertEqual(book,desired)
        self.assertEqual(event_targets(desired,account,reference,permission,.98,{stock:{"action":"exclude"}})[1],{})

    def test_news_timing_scope_and_source(self):
        prior = date(2026,10,30)
        today = date(2026,11,2)
        titles = pd.DataFrame([
            (prior,"1","某某银行：利润分配公告"), (prior,"2","某某银行：利润分配公告"),
            (prior,"3","证监会：深化资本市场改革"), (prior,"4","无关公司经营动态"),
            (today,"5","某某银行上调存款利率"), (prior,"6","某某银行：2026年第三季度报告（更正版）"),
            (prior,"7","港股公告精选｜某某银行拟增持"), (prior,"8","某某银行：关于召开临时股东会的通知"),
            (prior,"9","某某银行前三季度利润增长，分析师解读"),
            (prior,"10","央行降准公 告")],columns=["published_date","document_id","title"])
        def query(req):
            if req.resource_id == RESOURCE:
                self.assertEqual((req.start_date,req.end_date),(prior,prior))
                frame = titles
            else:
                frame = pd.DataFrame([("600001","某某银行")],columns=["symbol","name"])
            return Box(read_all=lambda:frame)
        ctx = Box(trading_date=today,data_cutoff=datetime(2026,11,2,tzinfo=BJ),data=Box(query=query))
        news = daily_news(ctx,prior,{},None,{"dividend":["600001"]})
        self.assertEqual(news["rows"],3)
        self.assertEqual({r["document_id"] for r in news["items"]},{"9","3"})
        event = next(r for r in news["items"] if r["document_id"]=="9")
        self.assertEqual((event["kind"],event["groups"]),("报道标题",["dividend"]))
        with self.assertRaises(ValueError):
            daily_news(ctx,today,{},None,{})
        def unavailable(req):
            raise DataClientError(code="DATA_NOT_AVAILABLE",message="no coverage")
        ctx.data=Box(query=unavailable)
        self.assertEqual(daily_news(ctx,prior,{},None,{})["status"],"DATA_NOT_AVAILABLE")

    def test_stock_review_checks_dates_issuer_filings_and_model_citations(self):
        prior,day = date(2026,10,30),date(2026,11,2)
        titles = pd.DataFrame([(prior,"1","甲方银行：关于公司债券实质性违约的公告"),
            (prior,"2","乙方公司：签订重大合同，合同金额超过上年度营业收入"),
            (prior,"3","丙方公司澄清债券违约传闻"),(prior,"4","丙方公司：债券实质性违约"),
            (prior,"5","某公司客户甲方银行发生债务违约"),(day,"6","乙方公司被立案调查")],
            columns=["published_date","document_id","title"])
        sec = pd.DataFrame([("600001","甲方银行"),("600002","乙方公司"),("600003","丙方公司")],columns=["symbol","name"])
        def query(req):
            return Box(read_all=lambda:titles if req.resource_id==RESOURCE else sec)
        ctx = Box(trading_date=day,data_cutoff=datetime(2026,11,2,tzinfo=BJ),data=Box(query=query))
        material = daily_news(ctx,prior,{},None,{"of1":["600001","600003"]},review=True,
                              targets={"other":{"600002":.5}})["stock_evidence"]
        self.assertEqual([(r["document_id"],r["direction"]) for r in material],[("1","exclude"),("2","boost")])
        rows = [dict(symbol=r["symbol"],ref=r["ref"],action=r["direction"],reason="经确认的个股事项") for r in material]
        ctx.llm = Box(generate_json=lambda *a,**kw:Box(content={"actions":rows}))
        actions,status = review_events(ctx,prior,material)
        self.assertEqual((status,actions["600001"]["action"],actions["600002"]["action"]),("reviewed","exclude","boost"))
        for key,value in [("symbol","600003"),("action","exclude"),("ref","E9")]:
            rows[1] = dict(symbol="600002",action="boost",ref="E2",reason="test")
            rows[1][key] = value
            self.assertEqual(review_events(ctx,prior,material),({},"review_failed"))

    def test_net_stock_overlay_partial_exit_ledger_and_no_new_symbols(self):
        s,p="600001","600002"
        desired={"of1.42":{s:200,p:250},"dividend":{s:200,p:250}}
        old={"of1.42":{s:200},"dividend":{s:200}}
        acc=Box(equity=100000.,positions={s:Box(quantity=400,sellable_quantity=200)})
        quotes={s:10.,p:10.}
        permissions=dict.fromkeys(quotes,(True,True))
        events={s:{"action":"exclude"},p:{"action":"boost"},"600099":{"action":"boost"}}
        claims,adjusted,base=event_targets(desired,acc,quotes,permissions,.98,events)
        self.assertEqual((base,adjusted),({s:400,p:500},{s:200,p:600}))
        book=settle(old,claims,adjusted)
        self.assertEqual(book,{"of1.42":{s:100,p:300},"dividend":{s:100,p:300}})
        permissions[s]=(True,False)
        self.assertEqual(event_targets(desired,acc,quotes,permissions,.98,events)[1][s],400)
        permissions[p]=(False,True)
        self.assertNotIn(p,event_targets(desired,acc,quotes,permissions,.98,events)[1])
        # A position retained only because it cannot be sold must never receive an event buy.
        self.assertEqual(event_targets({},acc,quotes,permissions,.98,{s:{"action":"boost"}})[1],{s:400})
        acc.positions[s].sellable_quantity=400
        self.assertNotIn(s,event_targets(desired,acc,quotes,dict.fromkeys(quotes,(True,True)),.98,events)[1])
        _,at_cap,_=event_targets({"of1.42":{p:500}},Box(equity=100000.,positions={}),quotes,
            dict.fromkeys(quotes,(True,True)),.05,{p:{"action":"boost"}})
        self.assertEqual(at_cap,{p:500})

    def test_prior_day_pnl_crossing_fees_and_dates(self):
        prior=date(2026,11,2)
        s="600001"
        record=attribute(str(prior),10000.,10249.,{"of1.42":{s:100}},{"of1.42":{s:50},"dividend":{s:100}},
            {s:10.},{s:12.},{s:10.5},[dict(symbol=s,direction="buy",price=11.,quantity=50,fee=1.)],
            {"of1":.5,"dividend":.5})
        self.assertEqual(record["strategies"]["dividend"],dict(budget=.5,net_pnl=99.,fee=1.))
        self.assertEqual(record["strategies"]["of1"]["net_pnl"],150.)
        self.assertEqual(read_performance(record,prior,["of1","dividend"])[1],"available")
        self.assertEqual(read_performance(record,date(2026,11,3),["of1","dividend"]),(None,"invalid"))
        self.assertEqual(read_performance(dict(record,closing_equity=10000.),prior,["of1","dividend"]),(None,"invalid"))
        record["strategies"]["dividend"]["budget"] = .4
        self.assertEqual(read_performance(record,prior,["of1","dividend"]),(None,"invalid"))

    def test_two_stage_plan_through_orders_and_external_settlement(self):
        day, prior = date(2026,11,3),date(2026,11,2)
        bad,good = "600001","600002"
        old = {"of1.42":{bad:200,good:250},"dividend":{bad:200,good:250}}
        packet = dict(version=1,trade_date=str(day),signal_date=str(prior),enabled=["of1","dividend"],mode="llm",
            dividend=dict(trade_date=str(day),signal_date=str(prior),monthly=False,low_vol=[],value=[],yesterday_up=[]),
            previous_performance=dict(as_of=str(prior),opening_equity=100000.,closing_equity=100000.,
                strategies={"of1":dict(net_pnl=100.,fee=1.,budget=.5),"dividend":dict(net_pnl=-100.,fee=1.,budget=.5)},
                holdings={"of1":[bad,good],"dividend":[bad,good]}))
        titles = pd.DataFrame([(prior,"a","甲方银行：确认债券实质性违约"),
            (prior,"b","乙方公司：已签订重大合同，合同金额超过上年度收入")],
            columns=["published_date","document_id","title"])
        def query(request):
            if request.resource_id==RESOURCE:
                return Box(read_all=lambda:titles)
            if request.resource_id=="reference.stock.securities":
                return Box(read_all=lambda:pd.DataFrame([(bad,"甲方银行"),(good,"乙方公司")],columns=["symbol","name"]))
            return ArchiveData(str(day)).query(request)
        prompts=[]
        def generate(prompt,schema,**kwargs):
            prompts.append(prompt)
            if len(prompts)==1:
                self.assertIn("0.200%",prompt)
                self.assertNotIn("债券实质性违约",prompt)
                return Box(content=dict(increase="of1",decrease="dividend",risk="normal",evidence="上日OF1净盈利100元"))
            payload=json.loads(prompt[prompt.index('{"已确定策略预算"'):])
            self.assertAlmostEqual(payload["已确定策略预算"]["of1"],.55)
            return Box(content={"actions":[dict(symbol=r["symbol"],action=r["direction"],ref=r["ref"],reason=r["title"])
                                           for r in payload["当日候选事件"]]})
        ctx=Box(trading_date=day,data_cutoff=datetime(2026,11,3,tzinfo=BJ),data=Box(query=query),llm=Box(generate_json=generate))
        positions={s:Box(quantity=n,sellable_quantity=200 if s==bad else n,mark_is_stale=False) for s,n in totals(old).items()}
        account=Box(equity=100000.,positions=positions)
        with TemporaryDirectory() as folder,chdir(folder):
            write_json(Path(PLANNING_MESSAGE_PATH),packet)
            write_json(Path(INITIALIZATION_PARAMETERS_PATH),dict(version=1,trade_date=str(day),as_of=str(prior),book=old))
            agent=Agent()
            plan=agent.prepare_daily(ctx)
            self.assertEqual((len(prompts),plan.performance_status,plan.stock_review_status),(2,"available","reviewed"))
            state=agent.initialize_execution(Box(trading_date=day,account=account),plan)
        clock=datetime(2026,11,3,14,50,tzinfo=BJ)
        execution=Box(account=account,decision_time=clock,execution_feedback=None,
                      rebalance_policy=Box(can_rebalance=True,remaining_rebalances=1))
        quote=dict.fromkeys(positions,10.)
        status={s:(True,True) for s in positions}
        batch=Box(last_sequence=225,data_gaps={},iter_bars=lambda:[Box(sequence=225,symbol=s,close=v) for s,v in quote.items()],
            instrument_statuses={(225,s):Box(buy_allowed=True,sell_allowed=True,limit_up=11.,limit_down=9.) for s in positions})
        result=agent.on_market_update(batch,execution,plan,state)
        self.assertEqual(result.action,"REBALANCE")
        actual={s:round(w*account.equity/quote[s]) for s,w in result.target_portfolio.weights.items()}
        self.assertEqual(actual,{bad:200,good:600})
        snap=dict(plan=plan.model_dump(),opening_book=old,equity=100000.,opening_equity=100000.,quotes=quote,
                  permissions=status,positions={s:[p.quantity,p.sellable_quantity] for s,p in positions.items()})
        external=closing_packet(snap,"executed",actual,"2026-11-04")["book"]
        execution.account=Box(positions={s:Box(quantity=n) for s,n in actual.items()})
        execution.decision_time=clock.replace(minute=55)
        execution.execution_feedback=Box(status="EXECUTED")
        self.assertEqual(agent.on_market_update(batch,execution,plan,result.state).state.book,external)
        self.assertEqual(totals(external),actual)

    def test_overlapping_unaffordable_tickets_net_to_one_board_lot(self):
        actual = {"000001": 100}
        desired = {"gru@2026-10-12": {"000001": 65.}, "of1.42": {"000001": 65.}}
        account = Box(equity=100000., positions={})
        self.assertEqual(target_shares(desired, account, {"000001":20.}, {"000001":(True, True)}, .98), actual)
        book = settle({}, desired, actual)
        self.assertEqual([book[k]["000001"] for k in sorted(book)], [50, 50])
        validate_book(book, date(2026,10,12), actual)
        desired["dividend"] = desired.pop("gru@2026-10-12")
        self.assertEqual(target_shares(desired,account,{"000001":20.},{"000001":(True,True)},.98),actual)
        self.assertEqual(settle({},desired,actual),{"dividend":{"000001":50},"of1.42":{"000001":50}})

    def test_no_unfunded_replacement_when_an_exit_is_blocked(self):
        rank = [f"{n:06d}" for n in range(100)]
        held = dict.fromkeys(rank[50:], 100)
        kept, new = of1_selection(rank, held, lambda s: s != rank[-1])
        self.assertEqual((len(kept),len(new)), (46,4))
        self.assertIn(rank[-1], kept)

    def test_t_plus_one_gross_and_concentration(self):
        account = Box(equity=100000.,positions={"000001":Box(quantity=2000,sellable_quantity=0)})
        price = {"000001":20., "000002":10.}
        status = dict.fromkeys(price, (True,True))
        desired = {"of1.42":{"000002":10000}}
        self.assertEqual(target_shares(desired, account, price, status, .42), {"000001":2000,"000002":200})
        self.assertEqual(target_shares(desired, account, price, status, .98)["000002"], 600)
        self.assertEqual(risk_cap(.98, 96999., 100000.), .60)

    def test_partial_buy_and_rejection_do_not_create_phantom_shares(self):
        old = {"of1.42":{"000001":100}}
        desired = {"of1.42":{"000001":100.}, "gru@2026-10-12":{"000001":200.}}
        book = settle(old, desired, {"000001":200})
        self.assertEqual(book["of1.42"], {"000001":100})
        self.assertEqual(totals(book), {"000001":200})
        state = State(ready=True,book=old,pending=desired,submitted=True)
        when = datetime(2026,10,12,14,55,tzinfo=BJ)
        context = Box(account=Box(),decision_time=when,execution_feedback=Box(
            status="REJECTED", rejection=Box(code="EXECUTION_CONSTRAINT_CHANGED")))
        result = Agent().on_market_update(None,context,None,state)
        self.assertEqual((result.action,result.state.book,result.state.pending), ("HOLD",old,{}))

    def test_stale_signals_and_missing_or_wrong_opening_ledger(self):
        packet = dict(version=1,trade_date="2026-10-12",signal_date="2026-10-09",
                      rankings={"gru":[f"{i:06d}" for i in range(1,31)]})
        with self.assertRaises(ValueError):
            validate_signals(packet,date(2026,10,13),date(2026,10,12))
        account = Box(equity=100000.,positions={"000001":Box(quantity=100)})
        today = date(2026,10,12)
        ctx = Box(account=account,trading_date=today)
        plan = Box(rankings={"gru":"000001"},trade_date=str(today),signal_date=packet["signal_date"], reason="fixed")
        with TemporaryDirectory() as folder, chdir(folder):
            self.assertFalse(Agent().initialize_execution(ctx,plan).ready)
            write_json(Path(INITIALIZATION_PARAMETERS_PATH), dict(version=1,trade_date=str(today),
                as_of=plan.signal_date,book={"of1.42":{"000001":200}}))
            self.assertFalse(Agent().initialize_execution(ctx,plan).ready)

    def test_registered_strategy_and_bounded_llm_budget(self):
        today = date(2026,10,12)
        vote = Box(generate_json=lambda *args, **kwargs: Box(content={"increase":"gru","decrease":"of1",
                                                                     "risk":"normal","evidence":"趋势减弱"}))
        ctx = Box(trading_date=today, data_cutoff=datetime(2026,10,12,tzinfo=BJ),
                  data=ArchiveData(str(today)), llm=vote)
        cold_start,_,_ = allocate(ctx,previous_sessions(ctx),"llm")
        self.assertAlmostEqual(cold_start["gru"],.5)
        with patch.dict(TEAM_BUDGETS, {"trend":.20}):
            targets = {"trend":{"600000":.25}}
            self.assertEqual(validate_targets({"targets":targets}), targets)
            weights, cap, note = allocate(ctx, previous_sessions(ctx), "llm",performance={"gru":{"净损益元":100.}})
            self.assertTrue(0 < cap <= .98)
            self.assertAlmostEqual(sum(weights.values()), 1.)
            self.assertAlmostEqual(weights["gru"], .8*.55)
            self.assertEqual(weights["trend"], .2)
            self.assertIn("趋势减弱", note)
            with self.assertRaises(ValueError):
                validate_targets({"targets":{"trend":{"600000":1.3}}})

    def test_missing_signal_preserves_verified_opening_book(self):
        book = {"of1.42":{"600000":100}}
        plan = Plan(trade_date="2026-10-12", signal_date="2026-10-09", reason="missing daily signal")
        ctx = Box(trading_date=date(2026,10,12), account=Box(equity=100000., positions={"600000":Box(quantity=100)}))
        with TemporaryDirectory() as folder, chdir(folder):
            write_json(Path(INITIALIZATION_PARAMETERS_PATH),dict(version=1, trade_date=plan.trade_date,
                as_of=plan.signal_date, book=book))
            state = Agent().initialize_execution(ctx,plan)
            self.assertFalse(state.ready)
            self.assertEqual(state.book,book)

    def test_dividend_buys_only_at_month_start_and_observes_open_board_exit(self):
        day = "2026-11-02"
        plan = Plan(trade_date=day, budgets={"dividend":.5}, dividend_monthly=True,
                    dividend_candidates=["000001","000002"])
        px = {"000001":10., "000002":12.}
        status = dict.fromkeys(px,(True,True))
        account = Box(equity=100000., positions={})
        bases = dict.fromkeys(px,10.)
        target = propose(plan,{},account,px,status,(),bases)["dividend"]
        self.assertEqual(target, {"000001":2500.})
        book = {"dividend":{"000001":100}}
        account.positions["000001"] = Box(quantity=100,sellable_quantity=100)
        plan.dividend_monthly = False
        plan.dividend_candidates = []
        plan.yesterday_up = ["000001"]
        self.assertEqual(propose(plan,book,account,px,status)["dividend"],book["dividend"])
        ctx = Box(decision_time=datetime(2026,11,3,10,tzinfo=BJ),account=account,execution_feedback=None)
        batch = Box(last_sequence=30,instrument_statuses={(30,"000001"):Box(buy_allowed=True,limit_up=11.)},data_gaps={})
        seen = Agent().on_market_update(batch,ctx,plan,State(ready=True,book=book)).state.opened_limits
        self.assertEqual(seen,["000001"])
        self.assertEqual(propose(plan,book,account,px,status,seen)["dividend"],{})
        account.positions["000001"].sellable_quantity = 0
        self.assertEqual(propose(plan,book,account,px,status,seen)["dividend"],book["dividend"])

    def test_two_strategy_votes_and_invalid_vote_fallback(self):
        day = date(2026,11,2)
        div = dict(trade_date=str(day),signal_date="2026-10-30",monthly=True,low_vol=["600001"],value=[],yesterday_up=[])
        with self.assertRaises(ValueError):
            validate_dividend({"dividend":dict(div,monthly=False)},day,"2026-10-30")
        with self.assertRaises(ValueError):
            validate_exposure({"previous_close_weights":{"cash":.6,"of1":.5,"dividend":.4}},["of1","dividend"])
        def decision(add,sub):
            vote = Box(generate_json=lambda *args,**kwargs:Box(content=dict(increase=add,decrease=sub,risk="normal",evidence="候选容量有限")))
            ctx = Box(trading_date=day,data_cutoff=datetime(2026,11,2,tzinfo=BJ),data=ArchiveData(str(day)),llm=vote)
            return allocate(ctx,previous_sessions(ctx),"llm",div,{},["of1","dividend"],performance={"of1":{"净损益元":50.}})
        for add,sub,weight in [("of1","dividend",.45),("dividend","of1",.55),("none","none",.5),("of1","of1",.5)]:
            budgets,cap,note = decision(add,sub)
            self.assertAlmostEqual(budgets["dividend"],weight)
            self.assertAlmostEqual(sum(budgets.values()),1.)
            self.assertNotIn("gru",budgets)
            self.assertEqual("fallback" in note,add==sub=="of1")


if __name__ == "__main__":
    unittest.main()
