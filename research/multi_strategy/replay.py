"""Exercise the submission lifecycle across trading days on archived signals and real CUFEL minutes."""
import argparse
from contextlib import chdir
from datetime import date, datetime, timedelta, time
import json
from math import isclose
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import numpy as np
from arena_sdk.agent import StrategyContext, ExecutionContext, ExecutionInitializationContext
from arena_sdk.daycheck import SimulatedExchange, run_day_simulation
from arena_sdk.errors import DataClientError
from arena_sdk.daycheck._harness import RUNTIME_LIMITS
from arena_sdk.exchange import PLANNING_MESSAGE_PATH, INITIALIZATION_PARAMETERS_PATH
from arena_sdk.llm.deterministic import DeterministicLLMPort
from arena_sdk.market import MarketUpdateBatch, MarketDataQuality, BAR_COLUMNS
from arena_sdk.market_status import MarketMinute, derive_market_status, MarketGapReason
from arena_sdk.payload import encode_payload, decode_payload, readonly_plan_view
from arena_sdk.runner import validate_invocation_inputs, validate_market_update_return

from signals import ROOT, GRU, add_strategy_options, calendar, packet_for, strategy_options, write_json
from agent import Agent, quantities
from allocation import BJ
from portfolio_book import event_targets, propose, risk_cap, totals
from performance import attribute
from close_book import closing_packet
from live_llm import AuditedLLM
from news import RESOURCE

TAPE = ROOT / "data/minute/2025-01-01_2026-11-12/bars"


class ArchiveData:
    def __init__(self, day):
        self.day = day

    def query(self, request):
        if request.resource_id == "reference.market.trading_calendar":
            dates = [date.fromisoformat(d) for d in calendar() if d <= self.day]
            frame = pd.DataFrame({"cal_date": dates, "exchange": "SSE", "is_open": "1"})
        elif request.resource_id == RESOURCE:
            if request.start_date != request.end_date or request.end_date >= date.fromisoformat(self.day):
                raise ValueError("invalid replay news cutoff")
            path = ROOT / "out/multi_strategy/news_archive" / f"eastmoney_{request.end_date}.parquet"
            if not path.is_file():
                raise DataClientError(code="DATA_NOT_AVAILABLE",message="Local day missing from news archive")
            frame = pd.read_parquet(path,columns=list(request.fields))
        elif request.resource_id == "reference.stock.securities":
            frame = pd.read_parquet(TAPE.parent/"metadata/securities.parquet",columns=list(request.fields))
            frame = frame.loc[frame.symbol.isin(request.symbols)]
        elif request.resource_id == "market.index.daily_bars":
            if not request.end_date < date.fromisoformat(self.day):
                raise ValueError("look-ahead in index data request")
            frame = pd.concat([pd.read_csv(GRU / "results" / f) for f in
                               ("csi300_close.csv", "csi300_close_2026.csv")]).rename(columns={"date":"trading_date"})
            frame = frame[frame.trading_date.between(str(request.start_date), str(request.end_date))].assign(symbol="000300")
        else:
            raise ValueError(f"unexpected data request {request.resource_id}")
        return SimpleNamespace(read_all=lambda: frame.loc[:, list(request.fields)].copy())


def restored(payload):
    wire = encode_payload(payload, limits=RUNTIME_LIMITS)
    return decode_payload(wire.canonical_bytes, expected_type=type(payload),
                          expected_schema_fingerprint=wire.schema_fingerprint, limits=RUNTIME_LIMITS)


def read_tape(day, names, dividend=False):
    times = [f"{day} 14:{minute:02d}:00" for minute in range(46, 56)] + [f"{day} 15:00:00"]
    if dividend:
        times.extend([f"{day} 09:{m}:00" for m in range(56,60)] + [f"{day} 10:00:00"])
    frame = pd.read_parquet(TAPE / f"date={day}", filters=[("symbol", "in", sorted(names)), ("date_time", "in", times)],
                            columns=["symbol", "date_time", *BAR_COLUMNS[4:]])
    frame["bar_end"] = pd.to_datetime(frame.date_time).astype("datetime64[ns]").dt.tz_localize(BJ)
    if frame.duplicated(["bar_end", "symbol"]).any():
        raise ValueError("duplicate minute")
    frame["bar_start"] = frame.bar_end.map(lambda end: end.to_pydatetime() - timedelta(minutes=1))
    frame["sequence"] = (221 + frame.bar_end.dt.minute - 46).astype("int64")
    morning = frame.bar_end.dt.hour < 12
    frame.loc[morning,"sequence"] = frame.bar_end[morning].dt.hour*60 + frame.bar_end[morning].dt.minute - 570
    if dividend:
        paths = [p for p in (ROOT/"out/dividend_inputs").glob("limits_*_*.parquet")
                 if p.stem.split("_")[1] <= day <= p.stem.split("_")[2]]
        bounds = pd.concat([pd.read_parquet(p) for p in paths]).drop_duplicates()
    else:
        bounds = pd.read_parquet(GRU / f"artifacts/minute_oos_2026/limits_{day[:7]}.parquet")
    bounds = bounds[bounds.trading_date.astype(str).eq(day)].set_index("symbol", verify_integrity=True)
    return frame, bounds


def market_status(when, symbol, price, volume, bounds):
    if symbol not in bounds.index or volume <= 0 or price <= 0:
        return derive_market_status(when, None, None, None, None, None)
    row = bounds.loc[symbol]
    if pd.isna(row.up_limit) or pd.isna(row.down_limit):
        return derive_market_status(when, None, None, None, None, None)
    return derive_market_status(when, False, True, float(row.up_limit), float(row.down_limit), price)


def batch_at(day, frame, names, limits, end_minute):
    end = datetime.combine(day, time(10) if end_minute == 0 else time(14, end_minute), BJ)
    rows = frame[frame.bar_end.gt(end-timedelta(minutes=5)) & frame.bar_end.le(end)].copy()
    for field in BAR_COLUMNS[4:]:
        rows[field] = rows[field].astype(float)
    valid_bounds = limits.dropna(subset=["up_limit", "down_limit"])
    valid_bounds = valid_bounds[(valid_bounds.up_limit > 0) & (valid_bounds.down_limit > 0)]
    rows = rows[(rows.close > 0) & (rows.volume > 0) & rows.symbol.isin(valid_bounds.index)
                & rows[list(BAR_COLUMNS[4:])].notna().all(axis=1)].sort_values(["sequence", "symbol"])
    statuses, gaps, minutes = {}, {}, []
    for offset in range(4,-1,-1):
        when = end - timedelta(minutes=offset)
        seq = (30 if end_minute == 0 else 221 + end_minute - 46) - offset
        minutes.append(MarketMinute(seq, when-timedelta(minutes=1), when))
        minute_rows = rows[rows.sequence == seq]
        for row in minute_rows.itertuples():
            statuses[seq, row.symbol] = market_status(when, row.symbol, row.close, row.volume, limits)
        for s in names.difference(minute_rows.symbol):
            statuses[seq, s] = derive_market_status(when, None, None, None, None, None)
            gaps[seq, s] = MarketGapReason.MISSING_BAR_AT_CUTOFF
    return MarketUpdateBatch(trading_date=day, first_sequence=minutes[0].sequence, last_sequence=minutes[-1].sequence,
        start_time=minutes[0].start_time, end_time=end, quality=MarketDataQuality.PARTIAL if gaps else MarketDataQuality.COMPLETE,
        warnings=(), bars=rows.loc[:, list(BAR_COLUMNS)], minutes=tuple(minutes),
        instrument_statuses=statuses, bar_absences={}, data_gaps=gaps)


def execute(exchange, result, batch, frame, bounds):
    # Assume immediate acceptance after 14:50. The 14:51 start has the archive end label 14:52.
    when = batch.end_time + timedelta(minutes=1)
    at_e = frame[frame.bar_end == when + timedelta(minutes=1)].set_index("symbol")
    prices = {r.symbol:r.close for r in batch.iter_bars() if r.sequence == batch.last_sequence}
    equity = exchange.equity(prices)
    target = result.target_portfolio
    request = f"daily-{batch.trading_date}"
    for s in sorted(set(target.weights) | set(exchange.holdings)):
        held = exchange.holdings[s].shares if s in exchange.holdings else 0
        qty = int((target.weights.get(s, 0.) * equity / prices[s]) // 100) * 100
        if qty == held:
            continue
        if s not in at_e.index or at_e.loc[s].volume <= 0 or not at_e.loc[s].open > 0:
            return exchange._rejected(44, target, batch, request, "PLATFORM_EXECUTION_PRICE_TIMEOUT", (s,))
        row = at_e.loc[s]
        status = market_status(when, s, row.open, row.volume, bounds)
        if (qty > held and not status.buy_allowed) or (qty < held and not status.sell_allowed):
            return exchange._rejected(44, target, batch, request, "EXECUTION_CONSTRAINT_CHANGED", (s,))
    result, _ = exchange.submit(decision=44, targets=target, batch=batch, open_price=at_e.open.to_dict(),
                                request_id=request, execution_minute=when)
    return result


def summarize(result, out):
    benchmark = pd.read_csv(GRU / "results/annual_nav.csv", index_col="date").csi300
    first = benchmark.index.get_loc(result.date.iloc[0])
    if first == 0:
        reference = benchmark.iloc[0]
    else:
        reference = benchmark.iloc[first-1]
    market = benchmark.loc[result.date].to_numpy() / reference
    account = result.equity.to_numpy() / 1_000_000.
    rows = []
    for name, values in [("portfolio", account), ("CSI300", market)]:
        nav = np.r_[1., values]
        returns = nav[1:]/nav[:-1] - 1.
        volatility = returns.std(ddof=1) if len(returns)>1 else 0.
        rows.append(dict(portfolio=name, start=result.date.iloc[0], end=result.date.iloc[-1], days=len(values),
            CR=nav[-1]-1., AR=nav[-1]**(252/len(values))-1., MDD=max(1-nav/np.maximum.accumulate(nav)),
            SR=returns.mean()/volatility*np.sqrt(252) if volatility else None))
    pd.DataFrame(rows).to_csv(out/"summary.csv", index=False)


def universe_for(packet):
    dividend = packet.get("dividend", {})
    return set().union(*packet["rankings"].values(),dividend.get("low_vol",[]),dividend.get("value",[]))


def run(start, end, mode, out, *, dividend_dir=None, include_gru=True, include_of1=True, master_signals=None, llm=None):
    calendar_days = calendar()
    dates = [d for d in calendar_days if start <= d <= end]
    if not dates:
        raise ValueError("no trading sessions")
    cash = 1_000_000.
    book, previous_marks = {}, {}
    daily, fills, allocations, portfolio, net_targets, stock_audit = [], [], [], [], [], []
    previous_performance = None
    out = out.resolve()
    for day_str in dates:
        day = date.fromisoformat(day_str)
        packet = packet_for(day_str, mode, dividend_dir=dividend_dir, include_gru=include_gru,
                            include_of1=include_of1, master_signals=master_signals)
        opening_nav = cash + sum(q*previous_marks[s] for s,q in totals(book).items())
        previous_weights = dict.fromkeys(packet["enabled"],0.)
        for source, sleeve in book.items():
            key = source.split(".")[0].split("@")[0]
            previous_weights[key] += sum(q*previous_marks[s] for s,q in sleeve.items())/opening_nav
        packet["previous_close_weights"] = dict(previous_weights,cash=cash/opening_nav)
        if previous_performance is not None:
            packet["previous_performance"] = previous_performance
        if mode == "llm":
            packet["news_holdings"] = {k:sorted({s for source,sleeve in book.items()
                if source.split(".")[0].split("@")[0]==k for s in sleeve}) for k in packet["enabled"]}
        names = set(totals(book)) | universe_for(packet)
        port = ArchiveData(day_str)
        folder = out / day_str
        write_json(folder / PLANNING_MESSAGE_PATH, packet)
        checkpoint = dict(version=1, trade_date=day_str, as_of=packet["signal_date"], book=book)
        write_json(folder / INITIALIZATION_PARAMETERS_PATH, checkpoint)
        start_cash = cash
        held = totals(book)
        exchange = SimulatedExchange(initial_capital=cash, opening_positions=held, opening_prices=previous_marks)
        now = datetime.combine(day, time(9, 15), BJ)
        schedule = exchange.schedule()
        init = ExecutionInitializationContext(trading_date=day, run_time=now, schedule=schedule,
            account=exchange.account(as_of=now, prices=previous_marks, sequence=None),
            rebalance_policy=exchange.rebalance_policy(now))
        midnight = datetime.combine(day, time(), BJ)
        planning = StrategyContext(trading_date=day, run_time=midnight, data_cutoff=midnight,
                                   data=port, llm=llm or DeterministicLLMPort())
        calls = llm.successes if llm else 0
        with chdir(folder):
            plan, _ = readonly_plan_view(restored(Agent().prepare_daily(planning)), limits=RUNTIME_LIMITS)
            state = restored(Agent().initialize_execution(init, plan))
        if not state.ready:
            raise ValueError(f"{day}: {state.reason}")
        if mode == "llm" and (not llm or llm.successes != calls+1+int(plan.stock_review_status=="reviewed")
                              or plan.stock_review_status=="review_failed" or not plan.reason.startswith("llm ")):
            raise ValueError(f"{day}: no accepted live decision; see llm_audit.jsonl")
        frame, bounds = read_tape(day_str, names, dividend_dir is not None)
        feedback, event_rows = None, []
        for minute in ((0,50,55) if dividend_dir is not None else (50,55)):
            batch = batch_at(day, frame, names, bounds, minute)
            marks = {r.symbol:r.close for r in batch.iter_bars() if r.sequence == batch.last_sequence}
            account = exchange.account(as_of=batch.end_time, prices=marks, sequence=batch.last_sequence)
            context = ExecutionContext(trading_date=day, decision_time=batch.end_time, account=account, schedule=schedule,
                                       rebalance_policy=exchange.rebalance_policy(batch.end_time), execution_feedback=feedback)
            validate_invocation_inputs(batch, context)
            if minute == 50:
                snapshot = dict(plan=plan.model_dump(mode="json"), opening_book=book, opening_equity=state.opening_equity,
                    equity=account.equity, quotes=marks, opened_limits=state.opened_limits,
                    dividend_bases={s:(v.limit_up+v.limit_down)/2 for (seq,s),v in batch.instrument_statuses.items()
                        if seq==batch.last_sequence and s in plan.dividend_candidates and v.limit_up and v.limit_down},
                    positions={s:[int(p.quantity), p.sellable_quantity]
                    for s,p in account.positions.items()}, permissions={
                    s:(v.buy_allowed is True, v.sell_allowed is True)
                    for (seq,s),v in batch.instrument_statuses.items() if seq == batch.last_sequence})
            result = validate_market_update_return(Agent().on_market_update(batch, context, plan, state),
                                                   expected_state_type=type(state))
            if minute==50 and plan.stock_events:
                before_targets, after_targets = {}, {}
                target_computed = result.action=="REBALANCE" or result.state.reason=="net shares unchanged"
                if target_computed:
                    intended = propose(plan,book,account,marks,snapshot["permissions"],state.opened_limits,snapshot["dividend_bases"])
                    _,after_targets,before_targets = event_targets(intended,account,marks,snapshot["permissions"],
                        risk_cap(plan.gross_cap,account.equity,state.opening_equity),plan.stock_events)
                for s,action in plan.stock_events.items():
                    event_rows.append(dict(date=day_str,symbol=s,**action,prior_shares=held.get(s,0),
                        strategy_target=before_targets.get(s,0) if target_computed else None,
                        reviewed_target=after_targets.get(s,0) if target_computed else None))
            state = restored(result.state)
            if result.action == "REBALANCE":
                if minute != 50:
                    raise AssertionError("unexpected second trade request")
                weights = result.target_portfolio.weights
                for s in sorted(set(weights) | set(held)):
                    weight = weights.get(s,0.)
                    qty = int((weight*account.equity/marks[s])//100)*100
                    net_targets.append(dict(date=day_str,symbol=s,prior_shares=held.get(s,0),target_shares=qty,
                        net_order_shares=qty-held.get(s,0),target_weight=weight))
                feedback = execute(exchange, result, batch, frame, bounds)
        valid = frame[frame.close.gt(0)].sort_values("bar_end").groupby("symbol").close.last().to_dict()
        opening_prices = previous_marks
        previous_marks = {s: valid[s] if s in valid else previous_marks[s] for s in exchange.holdings}
        account = exchange.account(as_of=datetime.combine(day, time(15), BJ), prices=previous_marks, sequence=240)
        book, cash = state.book, account.cash
        if state.pending or totals(book) != quantities(account):
            raise AssertionError("unreconciled close")
        if not include_gru and (any(k.startswith("gru") for k in book) or "gru" in plan.budgets):
            raise AssertionError("disabled GRU received capital")
        grouped = {k:sum(v for s,v in plan.budgets.items() if s.split(".")[0] == k) for k in packet["enabled"]}
        if not isclose(sum(plan.budgets.values()),1.) or any(v<0 for v in plan.budgets.values()):
            raise AssertionError("unbalanced capital allocation")
        actual = dict.fromkeys(packet["enabled"],0.)
        for symbol,qty in quantities(account).items():
            by = {k:sum(b.get(symbol,0) for source,b in book.items()
                        if source.split(".")[0].split("@")[0]==k) for k in actual}
            if sum(by.values()) != qty or qty%100:
                raise AssertionError("stock ownership differs from actual account lots")
            value = qty * previous_marks[symbol]
            portfolio.append(dict(date=day_str,symbol=symbol,shares=qty,market_value=value,
                                  weight=value/account.equity,**{f"{k}_shares":n for k,n in by.items()}))
            for k,n in by.items():
                actual[k] += n*previous_marks[symbol]/account.equity
        if not isclose(sum(actual.values())+account.cash/account.equity,1.,abs_tol=1e-9):
            raise AssertionError("holdings and cash do not reconcile")
        allocations.append(dict(date=day_str,**{f"{k}_budget":v for k,v in grouped.items()},
               gross_cap=plan.gross_cap,**{f"{k}_invested":v for k,v in actual.items()},
               cash_weight=account.cash/account.equity,decision=plan.reason))
        cash_check = start_cash
        for trade in exchange.trades:
            value = trade.price * trade.quantity
            fee = value * (.00025 if trade.direction == "buy" else .00075)
            assert trade.quantity % 100 == 0 and isclose(fee, trade.fee, abs_tol=1e-8)
            cash_check += (value if trade.direction == "sell" else -value) - fee
            fills.append(dict(date=day_str, **vars(trade)))
        assert isclose(cash_check, cash, abs_tol=1e-6)
        closing_inputs = dict(day=day_str,opening_equity=opening_nav,closing_equity=account.equity,
            opening_book=snapshot["opening_book"],closing_book=book,opening_prices=opening_prices,
            closing_prices=previous_marks,decision_prices=snapshot["quotes"],trades=[{
                k:getattr(t,k) for k in ("symbol","direction","quantity","price","fee")} for t in exchange.trades],budgets=grouped)
        previous_performance = attribute(**closing_inputs)
        write_json(folder/"closing_attribution_inputs.json",closing_inputs)
        write_json(folder/"performance.json",previous_performance)
        for item in event_rows:
            item.update(closing_shares=quantities(account).get(item["symbol"],0),execution=state.reason)
        stock_audit.extend(event_rows)
        daily.append(dict(date=day_str, equity=account.equity, cash=cash, names=len(account.positions),
                          gru_cohorts=sum(key.startswith("gru@") for key in book),
                          of1_sleeves=sum(key.startswith("of1.") for key in book),
                          overlaps=sum(sum(s in sleeve for sleeve in book.values()) > 1 for s in account.positions),
                          strategy_overlap=sum(len({k.split(".")[0].split("@")[0] for k,b in book.items() if s in b})>1
                                               for s in account.positions),
                          trades=len(exchange.trades), fee=sum(t.fee for t in exchange.trades),
                          rejected=len(exchange.rejections), gross_cap=plan.gross_cap, reason=state.reason))
        next_index = calendar_days.index(day_str)+1
        if next_index < len(calendar_days):
            outcome = feedback.status.value.lower() if feedback else (
                "net_unchanged" if state.reason == "net shares unchanged" else "hold")
            closing = quantities(account)
            checkpoint = closing_packet(snapshot, outcome, closing, calendar_days[next_index])
            if checkpoint["book"] != book:
                raise AssertionError("external checkpoint differs from the agent ledger")
            write_json(folder/"next_parameters.json", checkpoint)
            write_json(folder/"decision_snapshot.json", snapshot)
            write_json(folder/"closing_shares.json", closing)
    result = pd.DataFrame(daily)
    result.to_csv(out/"daily.csv", index=False)
    pd.DataFrame(allocations).to_csv(out/"allocations.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(portfolio).to_csv(out/"portfolio.csv",index=False)
    pd.DataFrame(net_targets).to_csv(out/"targets.csv",index=False)
    pd.DataFrame(stock_audit,columns=["date","symbol","action","ref","document_id","reason","prior_shares",
                 "strategy_target","reviewed_target","closing_shares","execution"]).to_csv(out/"stock_events.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(fills).to_csv(out/"fills.csv", index=False)
    summarize(result, out)
    if len(dates) >= 6 and ((include_gru and result.gru_cohorts.max() < 5)
                            or (include_of1 and result.of1_sleeves.max() != 5) or not result.trades.sum()):
        raise AssertionError("expected active strategy positions and fills")
    print(result.to_string(index=False), flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--start", default="2026-10-12")
    cli.add_argument("--end", default="2026-10-23")
    cli.add_argument("--mode", choices=("fixed", "rules", "llm"), default="fixed")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--daycheck", action="store_true")
    add_strategy_options(cli)
    args = cli.parse_args()
    options = strategy_options(args)
    profile = "team_" if args.team else ("master_" if args.master_only else "")
    dest = args.out or ROOT / "out/multi_strategy" / f"{profile}{args.mode}"
    llm = AuditedLLM(ROOT/".env",dest/("daycheck/llm_audit.jsonl" if args.daycheck else "llm_audit.jsonl")) if args.mode=="llm" else None
    if args.daycheck:
        msg = packet_for(args.start, args.mode, **options)
        msg["previous_close_weights"] = dict(dict.fromkeys(msg["enabled"],0.),cash=1.)
        universe = tuple(sorted(universe_for(msg)))
        report = run_day_simulation(ROOT/"submission", trading_date=date.fromisoformat(args.start), universe=universe,
            seed=42, data_port=ArchiveData(args.start), llm=llm or "deterministic", message=json.dumps(msg).encode(), out_dir=dest/"daycheck")
        print(report.overall, len(report.decisions), len(report.trades), report.errors, flush=True)
        assert report.overall == "PASS" and len(report.decisions) == 46 and report.trades and not report.rejections
        if llm and (llm.successes != llm.attempts or llm.successes not in (1,2)):
            raise AssertionError("daycheck did not receive a real model response")
    else:
        run(args.start, args.end, args.mode, dest, **options, llm=llm)
