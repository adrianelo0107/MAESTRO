"""Daily multi-strategy manager for a single CUFEL account."""
import json
from datetime import date, time
from pathlib import Path

from pydantic import Field
from arena_sdk.agent import ArenaAgent, ExecutionContext, ExecutionInitializationContext, StrategyContext
from arena_sdk.errors import DataClientError
from arena_sdk.exchange import INITIALIZATION_PARAMETERS_PATH, PLANNING_FEEDBACK_PATH, PLANNING_MESSAGE_PATH
from arena_sdk.execution import ExecutionResult, ExecutionStatus
from arena_sdk.market import MarketUpdateBatch
from arena_sdk.payload import DailyPlan, ExecutionState

from allocation import BJ, SLEEVES, TEAM_BUDGETS, allocate, previous_sessions, read_performance, symbol_ok, unified_targets, validate_dividend, validate_exposure, validate_signals, validate_targets
from news import daily_news
from stock_events import review_events
from portfolio_book import event_targets, propose, risk_cap, settle, validate_book


class Plan(DailyPlan):
    trade_date: str
    signal_date: str = ""
    active_since: str = ""
    rankings: dict[str, str] = Field(default_factory=dict)
    targets: dict[str, dict[str, float]] = Field(default_factory=dict)
    dividend_monthly: bool = False
    dividend_candidates: list[str] = Field(default_factory=list)
    yesterday_up: list[str] = Field(default_factory=list)
    budgets: dict[str, float] = Field(default_factory=dict)
    gross_cap: float = 0.
    reason: str = ""
    news_digest: str = ""
    performance_status: str = "missing"
    stock_review_status: str = "disabled"
    stock_events: dict[str,dict[str,str]] = Field(default_factory=dict)
    unified_opening: list[str] = Field(default_factory=list)
    unified_carry: list[str] = Field(default_factory=list)
    retain_lots: bool = False


class State(ExecutionState):
    ready: bool = False
    book: dict[str, dict[str, int]] = Field(default_factory=dict)
    pending: dict[str, dict[str, float]] = Field(default_factory=dict)
    submitted: bool = False
    opened_limits: list[str] = Field(default_factory=list)
    opening_equity: float = 0.
    reason: str = ""


def quantities(account):
    return {s: int(p.quantity) for s, p in account.positions.items()}


class Agent(ArenaAgent):
    def prepare_daily(self, context: StrategyContext) -> DailyPlan:
        plan = Plan(trade_date=str(context.trading_date))
        try:
            history = previous_sessions(context)
            plan.signal_date = str(history[-1])
            plan.active_since = str(history[-4])
            packet = json.loads(Path(PLANNING_MESSAGE_PATH).read_text(encoding="utf-8-sig"))
            if packet.get("mode")=="unified":
                weights,opening,carry=unified_targets(packet,context.trading_date,history[-1])
                plan.targets={"unified":weights}
                plan.unified_opening=opening
                plan.unified_carry=carry
                plan.retain_lots=packet.get("retain_lots") is True
                plan.gross_cap=.98
                plan.reason="Unified Top30/Drop5 stock portfolio"
                return self._feedback(plan)
            ranks = validate_signals(packet, context.trading_date, history[-1])
            targets = validate_targets(packet)
            dividend = validate_dividend(packet, context.trading_date, history[-1])
            default_families = list(SLEEVES if dividend else SLEEVES[:2])
            if "master" in ranks:
                default_families.append("master")
            enabled = packet.get("enabled", default_families)
            if (not isinstance(enabled,list) or not set(enabled).issubset((*SLEEVES,"master"))
                    or len(enabled) != len(set(enabled)) or ("of1" not in enabled and enabled != ["master"])
                    or ("of1" not in enabled and any(k.startswith("of1.") for k in ranks))
                    or ("dividend" in enabled) != (dividend is not None)
                    or ("gru" not in enabled and "gru" in ranks)
                    or ("master" in enabled) != ("master" in ranks)):
                raise ValueError("inconsistent enabled strategies")
            if "master" in ranks:
                names = ranks["master"].split(",")
                targets["master"] = dict.fromkeys(names, 1. / len(names))
            exposure = validate_exposure(packet, enabled)
            mode = packet.get("mode", "llm")
            families = [*enabled, *TEAM_BUDGETS]
            record = packet.get("previous_performance")
            perf,perf_status = read_performance(record,history[-1],families)
            budgets, gross, reason = allocate(context, history, mode, dividend, ranks, enabled, exposure, perf)
            news,events,review_status = None,{},"disabled"
            review = packet.get("stock_event_review",True)
            if type(review) is not bool:
                raise ValueError("invalid stock_event_review option")
            if mode == "llm" and review:
                held = packet.get("news_holdings", record.get("holdings",{}) if perf else {})
                if (not isinstance(held,dict) or set(held)-set(families)
                        or any(not isinstance(v,list) or not all(map(symbol_ok,v)) for v in held.values())):
                    review_status = "invalid_news_holdings"
                else:
                    try:
                        news = daily_news(context,history[-1],ranks,dividend,held,review=True,targets=targets)
                        family_budgets = {}
                        for key,value in budgets.items():
                            family = key.split(".")[0]
                            family_budgets[family] = family_budgets.get(family,0.)+value
                        events,review_status = review_events(context,history[-1],news["stock_evidence"],family_budgets)
                        if news["status"] not in ("ok","names_unavailable"):
                            review_status = news["status"]
                    except (DataClientError,ValueError,TypeError,KeyError,AttributeError):
                        review_status = "evidence_unavailable"
            plan = Plan(trade_date=str(context.trading_date), signal_date=str(history[-1]),
                        active_since=str(history[-4]), rankings=ranks, targets=targets, budgets=budgets,
                        gross_cap=gross, reason=reason, news_digest=json.dumps(news,ensure_ascii=False) if news else "",
                        stock_events=events,stock_review_status=review_status,performance_status=perf_status,
                        dividend_monthly=bool(dividend and dividend["monthly"]),
                        dividend_candidates=list(dict.fromkeys(dividend["low_vol"]+dividend["value"])) if dividend else [],
                        yesterday_up=dividend["yesterday_up"] if dividend else [])
        except (OSError, DataClientError, ValueError, TypeError, KeyError, AttributeError) as exc:
            plan.reason = f"hold: unavailable daily inputs ({type(exc).__name__})"
        return self._feedback(plan)

    @staticmethod
    def _feedback(plan):
        try:
            path = Path(PLANNING_FEEDBACK_PATH)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{plan.trade_date}  {plan.reason}\n\n预算 {plan.budgets}\n"
                            f"\n股票仓位上限 {plan.gross_cap:.1%}\n上期业绩 {plan.performance_status}\n"
                            f"个股复核 {plan.stock_review_status} {json.dumps(plan.stock_events,ensure_ascii=False)}\n", encoding="utf-8")
        except OSError:
            pass
        return plan

    def initialize_execution(self, context: ExecutionInitializationContext, plan: DailyPlan) -> ExecutionState:
        state = State(opening_equity=context.account.equity, reason=plan.reason)
        if not plan.signal_date or plan.trade_date != str(context.trading_date):
            return state
        try:
            path = Path(INITIALIZATION_PARAMETERS_PATH)
            book = {}
            if path.is_file():
                item = json.loads(path.read_text(encoding="utf-8-sig"))
                if (item.get("version") != 1 or item.get("trade_date") != plan.trade_date
                        or item.get("as_of") != plan.signal_date):
                    raise ValueError("ledger date or version mismatch")
                book = item["book"]
            actual=quantities(context.account)
            if "unified" in plan.targets:
                if set(actual)!=set(plan.unified_opening):
                    raise ValueError("unified plan and opening positions differ")
                # The custody account is sufficient for a portfolio with no strategy sleeves.
                if path.is_file():
                    validate_book(book,date.fromisoformat(plan.signal_date),actual)
                book={"unified":actual}
            validate_book(book, date.fromisoformat(plan.signal_date), actual)
            state.book = book
            state.ready = bool(plan.rankings or plan.targets or "dividend" in plan.budgets)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            state.reason = f"hold: invalid opening ledger ({type(exc).__name__})"
        return state

    def on_market_update(self, update: MarketUpdateBatch, context: ExecutionContext,
                         plan: DailyPlan, state: ExecutionState) -> ExecutionResult:
        account = context.account
        feedback = context.execution_feedback
        if state.submitted and state.pending and feedback is not None:
            if feedback.status == ExecutionStatus.EXECUTED:
                state.book = settle(state.book, state.pending, quantities(account))
                state.reason = "filled and reconciled"
            elif feedback.status == ExecutionStatus.REJECTED:
                state.reason = "rejected: " + feedback.rejection.code
            state.pending = {}
        clock = context.decision_time.astimezone(BJ).time()
        if state.ready and clock == time(10) and "dividend" in plan.budgets:
            watched = set(plan.yesterday_up).intersection(state.book.get("dividend", {}))
            state.opened_limits = sorted(s for (seq,s), v in update.instrument_statuses.items()
                if seq == update.last_sequence and s in watched and v.buy_allowed is True
                and v.limit_up is not None and (seq,s) not in update.data_gaps)
            return ExecutionResult.hold(state=state)
        if (not state.ready or state.submitted or clock != time(14, 50)
                or not context.rebalance_policy.can_rebalance or context.rebalance_policy.remaining_rebalances < 1):
            return ExecutionResult.hold(state=state)
        quotes = {bar.symbol: bar.close for bar in update.iter_bars() if bar.sequence == update.last_sequence
                  and bar.close > 0 and (bar.sequence, bar.symbol) not in update.data_gaps}
        if any(s not in quotes or p.mark_is_stale for s, p in account.positions.items()):
            state.reason = "hold: missing holding mark"
            return ExecutionResult.hold(state=state)
        status = {s: (v.buy_allowed is True, v.sell_allowed is True)
                  for (seq, s), v in update.instrument_statuses.items() if seq == update.last_sequence}
        cap = risk_cap(plan.gross_cap, account.equity, state.opening_equity)
        try:
            bases = {s:(v.limit_up+v.limit_down)/2 for (seq,s),v in update.instrument_statuses.items()
                     if seq == update.last_sequence and v.limit_up and v.limit_down and s in plan.dividend_candidates}
            desired = propose(plan, state.book, account, quotes, status, state.opened_limits, bases)
            desired,target,_ = event_targets(desired,account,quotes,status,cap,plan.stock_events,retain_lots=plan.retain_lots)
        except ValueError as exc:
            state.reason = f"hold: {exc}"
            return ExecutionResult.hold(state=state)
        if target == quantities(account):
            state.book = settle(state.book, desired, target)
            state.reason = "net shares unchanged"
            return ExecutionResult.hold(state=state)
        # A tiny sub-share margin keeps the SDK's floor from losing a lot at a floating-point boundary.
        weights = {s: ((n + 1e-7) * quotes[s]) / account.equity for s, n in target.items()}
        if sum(weights.values()) > 1:
            state.reason = "hold: insufficient cash buffer"
            return ExecutionResult.hold(state=state)
        state.pending = desired
        state.submitted = True
        state.reason = "awaiting execution feedback"
        return ExecutionResult.rebalance_to(target_weights=weights, state=state)
