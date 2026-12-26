"""Replay one unified plan through the CUFEL SDK with archived intraday quotes."""
import argparse
from contextlib import chdir
from datetime import date, datetime, time
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from replay import (Agent, ArchiveData, BJ, PLANNING_MESSAGE_PATH, DeterministicLLMPort,
                    ExecutionContext, ExecutionInitializationContext, SimulatedExchange, StrategyContext,
                    RUNTIME_LIMITS, batch_at, execute, quantities, read_tape, readonly_plan_view,
                    restored, totals, validate_invocation_inputs, validate_market_update_return, write_json)


class NoLLM(DeterministicLLMPort):
    def generate_json(self,*args,**kwargs):
        raise AssertionError("Unexpected LLM call in unified mode")

    generate_text=generate_json


def check(snapshot,packet,expect_hold=False):
    day=date.fromisoformat(packet["trade_date"])
    account=snapshot["account"]
    held=account["shares"]
    previous_marks={s:snapshot["market"]["prices"][s] for s in held}
    cash=account["equity"]-sum(q*previous_marks[s] for s,q in held.items())
    exchange=SimulatedExchange(initial_capital=cash,opening_positions=held,opening_prices=previous_marks)
    now=datetime.combine(day,time(),BJ)
    planner=StrategyContext(trading_date=day,run_time=now,data_cutoff=now,data=ArchiveData(str(day)),llm=NoLLM())
    opening=datetime.combine(day,time(9,15),BJ)
    init=ExecutionInitializationContext(trading_date=day,run_time=opening,schedule=exchange.schedule(),
        account=exchange.account(as_of=opening,prices=previous_marks,sequence=None),rebalance_policy=exchange.rebalance_policy(opening))
    agent=Agent()
    with TemporaryDirectory() as folder,chdir(folder):
        write_json(Path(PLANNING_MESSAGE_PATH),packet)
        plan,_=readonly_plan_view(restored(agent.prepare_daily(planner)),limits=RUNTIME_LIMITS)
        state=restored(agent.initialize_execution(init,plan))
        assert state.ready and plan.targets["unified"]==packet["weights"]
        assert plan.retain_lots == packet.get("retain_lots",False)
    names=set(held)|set(packet["weights"])
    frame,limits=read_tape(str(day),names)
    feedback=None; requests=0
    for minute in (50,55):
        batch=batch_at(day,frame,names,limits,minute)
        marks={r.symbol:r.close for r in batch.iter_bars() if r.sequence==batch.last_sequence}
        context=ExecutionContext(trading_date=day,decision_time=batch.end_time,
            account=exchange.account(as_of=batch.end_time,prices=marks,sequence=batch.last_sequence),
            schedule=exchange.schedule(),rebalance_policy=exchange.rebalance_policy(batch.end_time),execution_feedback=feedback)
        validate_invocation_inputs(batch,context)
        result=validate_market_update_return(agent.on_market_update(batch,context,plan,state),expected_state_type=type(state))
        state=restored(result.state)
        if result.action=="REBALANCE":
            assert minute==50
            requests+=1
            feedback=execute(exchange,result,batch,frame,limits)
    actual=quantities(context.account)
    if expect_hold:
        assert requests==0 and state.reason=="net shares unchanged" and actual==held and not exchange.trades
    else:
        assert requests==1 and state.reason=="filled and reconciled"
    assert totals(state.book)==actual
    assert len(actual)<=30 and len(set(held)-set(actual))<=5
    return dict(date=str(day),requests=requests,trades=len(exchange.trades),llm_calls=0,
                held_before=len(held),held_after=len(actual),exits=len(set(held)-set(actual)),status=state.reason)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot","plan","result"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--expect-hold",action="store_true",help="Require verified, unchanged shares and no request")
    args=parser.parse_args()
    result=check(json.loads(args.snapshot.read_text(encoding="utf-8-sig")),json.loads(args.plan.read_text(encoding="utf-8-sig")),args.expect_hold)
    write_json(args.result,result)
    print(result)
