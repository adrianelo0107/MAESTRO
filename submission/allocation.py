"""Daily strategy inputs and bounded portfolio budgets for the CUFEL agent."""
from datetime import date, datetime, time, timezone, timedelta
import json
from math import isfinite, log, sqrt
from statistics import stdev

from arena_sdk.data import DataRequest
from arena_sdk.errors import DataClientError, LLMClientError


from portfolio_rules import (
    MASTER_TOP_K, OF1, SINGLE_CAP, SLEEVES, STRATEGIES, TEAM_BUDGETS,
    market_cap, symbol_ok, team_budgets,
)

BJ = timezone(timedelta(hours=8))


def query(context, resource, fields, **filters):
    return context.data.query(DataRequest(resource_id=resource, fields=fields, **filters)).read_all()


def previous_sessions(context):
    rows = query(context, "reference.market.trading_calendar", ("cal_date", "exchange", "is_open"))
    sessions = sorted({date.fromisoformat(str(row.cal_date)[:10]) for row in rows.itertuples()
                       if str(row.exchange) == "SSE" and str(row.is_open) == "1"})
    if context.trading_date not in sessions:
        raise ValueError("trading date missing from SSE calendar")
    history = sessions[:sessions.index(context.trading_date)]
    if len(history) < 5 or datetime.combine(history[-1], time(15), BJ) > context.data_cutoff:
        raise ValueError("previous closed sessions unavailable")
    return history


def unified_targets(packet, today, prior):
    if (packet.get("mode")!="unified" or packet.get("version")!=1
            or packet.get("trade_date")!=str(today) or packet.get("signal_date")!=str(prior)):
        raise ValueError("unified plan date or version mismatch")
    weights=packet.get("weights")
    opening=packet.get("opening_symbols")
    carry=packet.get("carry_only")
    for names in (opening,carry):
        if (not isinstance(names,list) or len(names)>30 or not all(map(symbol_ok,names))
                or len(set(names))!=len(names)):
            raise ValueError("invalid unified opening or carry list")
    if (not isinstance(weights,dict) or len(weights)>30 or not all(map(symbol_ok,weights))
            or not all(type(v) in (int,float) and isfinite(v) and 0<v<=SINGLE_CAP+1e-10 for v in weights.values())
            or sum(weights.values())>.98+1e-9 or len(set(opening)-set(weights))>5
            or not set(carry).issubset(set(opening)&set(weights))):
        raise ValueError("invalid Top30/Drop5 targets")
    return weights,opening,carry


def validate_signals(packet, today, previous):
    if (packet.get("version") != 1 or packet.get("trade_date") != str(today)
            or packet.get("signal_date") != str(previous)):
        raise ValueError("signal dates or version mismatch")
    rankings = packet.get("rankings", {})
    if not isinstance(rankings, dict) or not set(rankings).issubset(STRATEGIES):
        raise ValueError("unknown ranking source")
    for key, names in rankings.items():
        if not isinstance(names, list) or not all(map(symbol_ok, names)) or len(set(names)) != len(names):
            raise ValueError(f"invalid ranking for {key}")
        if (key == "gru" and len(names) != 30) or (key in OF1 and not 50 <= len(names) <= 300):
            raise ValueError(f"invalid ranking length for {key}")
        if key == "master" and not MASTER_TOP_K <= len(names) <= 300:
            raise ValueError("invalid MASTER ranking length")
    return {key: ",".join(names[:MASTER_TOP_K] if key == "master" else names) for key, names in rankings.items()}


def validate_targets(packet):
    targets = packet.get("targets", {})
    if not isinstance(targets, dict) or not set(targets).issubset(TEAM_BUDGETS):
        raise ValueError("unknown target source")
    for weights in targets.values():
        if (not isinstance(weights, dict) or len(weights) > 256 or
                not all(symbol_ok(k) and type(v) in (int, float) and isfinite(v) and 0 <= v <= 1
                        for k, v in weights.items()) or sum(weights.values()) > 1.):
            raise ValueError("invalid long-only sleeve")
    return targets



def validate_dividend(packet, today, prior):
    if "dividend" not in packet:
        return None
    signal = packet["dividend"]
    if (not isinstance(signal, dict) or signal.get("trade_date") != str(today)
            or signal.get("signal_date") != str(prior)
            or signal.get("monthly") is not (str(today)[:7] != str(prior)[:7])):
        raise ValueError("invalid dividend signal date or rebalance flag")
    for key, limit in (("low_vol",5), ("value",3), ("yesterday_up",6000)):
        names = signal.get(key)
        if (not isinstance(names,list) or len(names)>limit or not all(map(symbol_ok,names))
                or len(names) != len(set(names))):
            raise ValueError("invalid dividend symbols")
    if not signal["monthly"] and (signal["low_vol"] or signal["value"]):
        raise ValueError("unexpected mid-month candidates")
    return signal


def validate_exposure(packet, enabled):
    previous = packet.get("previous_close_weights")
    if previous is None:
        return None
    if (not enabled or not isinstance(previous,dict) or set(previous) != set(enabled) | {"cash"}
            or any(type(v) not in (int,float) or not isfinite(v) or not 0 <= v <= 1 for v in previous.values())
            or abs(sum(previous.values())-1.) > 1e-6):
        raise ValueError("invalid prior closing account weights")
    return previous


def read_performance(record, prior, active):
    if record is None:
        return None, "missing"
    try:
        if record["as_of"] != str(prior) or set(record["strategies"]) != set(active):
            raise ValueError("stale or incomplete attribution")
        opening, closing = record["opening_equity"], record["closing_equity"]
        if not all(type(x) in (float,int) and isfinite(x) and x>0 for x in (opening,closing)):
            raise ValueError("invalid equity")
        summary = {}
        for key in active:
            row = record["strategies"][key]
            pnl, budget, fee = (row[k] for k in ("net_pnl","budget","fee"))
            if (not all(type(x) in (int,float) and isfinite(x) for x in (pnl,budget,fee))
                    or not 0<budget<=1 or fee<0):
                raise ValueError("invalid attribution")
            summary[key] = dict(净损益元=round(pnl,2),费用元=round(fee,2),
                                预算收益率=f"{pnl/(opening*budget):.3%}",对账户收益贡献=f"{pnl/opening:.3%}")
        if abs(sum(r["budget"] for r in record["strategies"].values())-1.) > 1e-6:
            raise ValueError("strategy budgets do not sum to one")
        if abs(sum(r["net_pnl"] for r in record["strategies"].values())-(closing-opening))>.02:
            raise ValueError("PnL differs from account")
        return summary,"available"
    except (KeyError,ValueError,TypeError,AttributeError):
        return None,"invalid"


def allocate(context, history, mode, dividend=None, ranks=None, enabled=None, exposure=None, performance=None):
    active = enabled or (SLEEVES if dividend is not None else SLEEVES[:2])
    base = team_budgets(active)
    if mode == "fixed":
        return base, .98, "fixed"
    if mode not in ("rules", "llm"):
        raise ValueError("unknown allocation mode")
    try:
        days = history[-21:]
        rows = query(context, "market.index.daily_bars", ("symbol", "trading_date", "close"),
                     symbols=("000300",), start_date=days[0], end_date=days[-1])
        index = rows[rows.symbol == "000300"].sort_values("trading_date")
        close = index.close.astype(float).tolist()
        if (len(days) != 21 or list(index.trading_date.astype(str)) != list(map(str, days))
                or not all(isfinite(p) and p > 0 for p in close)):
            raise ValueError("incomplete CSI 300 history")
        momentum = close[-1] / close[0] - 1
        short = close[-1] / close[-6] - 1
        drawdown = close[-1] / max(close) - 1
        vol = stdev(log(b/a) for a, b in zip(close, close[1:])) * sqrt(252)
    except (DataClientError, KeyError, TypeError, ValueError, AttributeError):
        return base, .98, "index unavailable; fixed fallback"
    gross = market_cap(momentum, vol)
    note = f"rules r20={momentum:.4f}, vol20={vol:.4f}"
    if mode == "rules":
        return base, gross, note
    choices = ["none", *active] if len(active)>1 else ["none"]
    fields = {k:{"type":"string","enum":choices} for k in ("increase","decrease")}
    fields.update(risk={"type":"string","enum":["normal","cautious"]}, evidence={"type":"string"})
    schema = {"type":"object","properties":fields,"required":list(fields),"additionalProperties":False}
    names = set((ranks or {}).get("gru","").split(",")) - {""}
    of1 = set().union(*[set((ranks or {}).get(k,"").split(",")[:50]) for k in OF1]) - {""}
    signals = []
    if "gru" in active:
        signals.append(f"GRU在沪深300中按5日预测选Top30，每日新建一批，持有5日。新批与OF1各前50并集重合{len(names & of1)}只。")
    if "of1" in active:
        signals.append(f"OF1在沪深300做1日预测，五种子各自Top50/Drop5，各前50合并后覆盖{len(of1)}只。")
    if "master" in active:
        master = set(ranks["master"].split(","))
        signals.append(f"MASTER是一个沪深300截面策略，将五个模型的截面百分位取均值。"
                       f"标签为信号日D的收盘价close[D+5]/close[D+1]-1，跨4个交易日。"
                       f"每天按最新排名等权配置前{len(master)}只。")
        if "of1" in active:
            signals.append(f"MASTER与OF1前50并集重合{len(master & of1)}只。")
    if dividend is not None:
        candidates = set(dividend["low_vol"]+dividend["value"])
        if "master" in active and dividend["monthly"]:
            signals.append(f"MASTER与当日红利新候选重合{len(master & candidates)}只。")
        signals.append("红利策略在全A适格股票中配置红利低波5只和红利价值3只。"
                       + (f"本日为月初换仓，去重候选{len(candidates)}只，与OF1前50并集重合{len(candidates & of1)}只。"
                          f"在每股6%上限下，仅这批候选最多承载总账户{len(candidates)*SINGLE_CAP:.0%}，重叠会进一步占用额度。"
                          if dividend["monthly"] else "本日月中延续持仓，不能新增红利股票，可因开板或风控减仓。"))
    if exposure:
        signals.append("上期收盘已成交占净值比例为 "+", ".join(f"{k} {v:.1%}" for k,v in exposure.items())+"。")
    signals.append(("上一交易日各策略实际扣费后表现（预算收益率分母为昨日期初净值乘昨日策略预算）："
                    +json.dumps(performance,ensure_ascii=False)) if performance else
                   "上一交易日缺少可用的策略收益归因，策略间保持等权。")
    transfer = ("可将5个百分点从一个策略移至另一个，或两者都填none。"
                if len(active)>1 else "当前仅启用MASTER，名义预算100%，increase和decrease均填none，只需评估总仓风险。")
    prompt = (
        f"你是 CUFEL-Q Star 学生组合的盘前资金配置与风险负责人。决策日 {context.trading_date}，"
        f"行情和账户截至 {days[-1]} 收盘。沪深300近5日收益 {short:.2%}，近20日收益 {momentum:.2%}，"
        f"20日对数收益年化波动率 {vol:.2%}，距21个收盘点最高值 {drawdown:.2%}。"
        f"{''.join(signals)}"
        f"当前可配置策略为 {','.join(active)}，从等预算出发。明确说明期限、集中或重叠风险与指标的联系；"
        "先比较上一交易日各个启用策略的实际预算收益率、费用及收益贡献，再结合策略容量和指数风险决定预算，理由引用实绩。"
        "单日盈亏并不能证明长期优势。若一方受单股上限或调仓日程限制有闲置预算，另一方有可执行信号，"
        "可把闲置部分向可执行的一方转移；当市场风险高时也可有意保留现金。区分风险预算与实际仓位。"
        f"证据不足时保持中性。{transfer}"
        f"规则总仓上限 {gross:.0%}，normal沿用，cautious再降5个百分点。"
        "账户合并各策略股票需求后按整手成交；单股上限6%，T+1、方向限制、现金优先，盘中亏损超3%降至60%。"
        '只返回一个JSON对象，例如 {"increase":"none","decrease":"none","risk":"normal","evidence":"一句简短的中文理由"}。'
        f"increase和decrease只能取 {','.join(choices)}；有方向时须选择不同的两项，理由须引用输入指标。"
    )
    try:
        vote = context.llm.generate_json(prompt, schema, max_output_tokens=4096).content
        add, sub, risk, reason = (vote[k] for k in ("increase","decrease","risk","evidence"))
        if (add not in choices or sub not in choices or (add == "none") != (sub == "none")
                or (add != "none" and add == sub) or risk not in ("normal","cautious")
                or not isinstance(reason,str) or not reason.strip()):
            raise ValueError("invalid portfolio decision")
        if not performance and add != "none":
            add = sub = "none"
            reason = "上期策略业绩不可用，采用等预算。"
        return team_budgets(active,add,sub), gross-(.05 if risk=="cautious" else 0.), (
            f"llm {sub}->{add}, {risk}: {reason[:240]}")
    except (LLMClientError, ValueError, TypeError, KeyError):
        return base, gross, note + "; rules fallback"
