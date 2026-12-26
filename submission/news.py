"""Build a bounded, dated evidence set for the planning model."""
from datetime import timedelta, timezone
import re
from unicodedata import normalize

from arena_sdk.data import DataRequest
from arena_sdk.errors import DataClientError
from stock_events import event_direction


RESOURCE = "text.news.eastmoney_articles"
FIELDS = ("published_date", "document_id", "title")
MARKET = re.compile(r"(?:中国人民银行|^人民银行|^央行|^证监会|^中国证监会|^国务院|财政部).{0,24}(?:降准|降息|逆回购|货币政策|流动性|稳市场|资本市场|财政政策|印花税)|沪深300指数")
EVENT = re.compile(r"分红|派息|利润分配|减持|增持|回购|业绩预告|业绩快报|年度报告|季度报告|半年度报告|违约|立案|重大诉讼|退市")
# Eastmoney serves news and republished filings under the same article URLs.
FILING_TITLE = re.compile(
    r"公告|通告|(?:^|:)关于.{0,100}(?:通知|议案|说明|回复|意见|决定)"
    r"|(?:年度报告|季度报告|年报|季报|半年报|业绩预告|业绩快报|审计报告|股东会通知|股东大会通知"
    r"|会议决议|会议资料|法律意见书|核查意见|投资者关系活动记录表|公司章程)"
    r"(?:全文|摘要)?(?:\([^)]*\))*$"
)


def daily_news(context, prior, ranks, dividend, holdings, *, review=False, targets=None):
    brief = {"as_of":str(prior), "source":RESOURCE, "status":"ok", "rows":0, "items":[]}
    if review:
        brief["stock_evidence"] = []
    cutoff = context.data_cutoff.astimezone(timezone(timedelta(hours=8)))
    if prior >= context.trading_date or prior + timedelta(days=1) > cutoff.date():
        raise ValueError("news date is not completely visible at cutoff")
    try:
        rows = context.data.query(DataRequest(resource_id=RESOURCE, fields=FIELDS,
            start_date=prior,end_date=prior)).read_all()
    except DataClientError as exc:
        brief["status"] = exc.error_info.code
        return brief
    groups = {k:set(v) for k,v in holdings.items()}
    for key, names in ranks.items():
        family = key.split(".")[0]
        groups.setdefault(family,set()).update(names.split(",")[:55 if review else 50])
    if dividend:
        groups.setdefault("dividend",set()).update(dividend["low_vol"]+dividend["value"])
    for key, weights in (targets or {}).items():
        groups.setdefault(key,set()).update(s for s,w in weights.items() if w>0)
    symbols = sorted(set().union(*groups.values()))
    aliases = {s:s for s in symbols}
    if symbols:
        try:
            securities = context.data.query(DataRequest(resource_id="reference.stock.securities",
                fields=("symbol","name"),symbols=tuple(symbols))).read_all()
            for row in securities.itertuples():
                if isinstance(row.name,str) and len(row.name.strip())>=3 and row.symbol in aliases:
                    aliases[row.name.strip()] = row.symbol
        except DataClientError:
            brief["status"] = "names_unavailable"
    pattern = re.compile("|".join((r"(?<!\d)"+key+r"(?!\d)" if key.isdigit() else re.escape(key))
                         for key in sorted(aliases,key=lambda k:(-len(k),k)))) if aliases else None
    pools = {k:[] for k in ["market",*sorted(groups)]}
    seen_titles = set()
    material = {}
    disputed = set()
    for row in rows.sort_values("document_id").itertuples():
        if str(row.published_date) != str(prior) or not isinstance(row.title,str) or not isinstance(row.document_id,str):
            continue
        title = " ".join(row.title.split())
        filing = bool(FILING_TITLE.search("".join(normalize("NFKC",title).split())))
        if filing and not review:
            continue
        brief["rows"] += int(not filing)
        title_key = re.sub(r"[\W_]+","",title)
        if not title_key or title_key in seen_titles or not row.document_id:
            continue
        seen_titles.add(title_key)
        mentions = pattern.findall(title) if pattern else []
        matched = {aliases[m] for m in mentions}
        if review and len(matched)==1:
            symbol = next(iter(matched))
            # Require a named issuer in subject position, not a passing mention.
            subject = any(title.startswith(m) or title.startswith("证监会对"+m) for m in mentions)
            if subject:
                if re.search("澄清|辟谣|否认|不实|未被立案|未发生违约|撤销立案", title):
                    disputed.add(symbol)
                direction = event_direction(title)
                if direction:
                    material.setdefault(symbol,[]).append(dict(document_id=row.document_id,symbol=symbol,
                        direction=direction,title=title[:200],groups=sorted(k for k,v in groups.items() if symbol in v),
                        held=any(symbol in v for v in holdings.values()),
                        kind="公告类标题（东方财富收录）" if filing else "报道标题"))
        if filing:
            continue
        related = [k for k in groups if groups[k] & matched]
        market = bool(MARKET.search(title))
        if not related and not market:
            continue
        item = dict(document_id=row.document_id, title=title[:140], kind="报道标题",
                    symbols=sorted(matched), groups=sorted(related))
        priority = (not bool(EVENT.search(title)), row.document_id)
        for group in related:
            pools[group].append((priority,item))
        if market:
            pools["market"].append(((False,row.document_id),item))
    seen_ids = set()
    for group, pool in pools.items():
        selected = set()
        for _, item in sorted(pool,key=lambda x:x[0]):
            topic = tuple(item["symbols"]) if group != "market" else item["title"][:7]
            if item["document_id"] in seen_ids or topic in selected:
                continue
            seen_ids.add(item["document_id"])
            selected.add(topic)
            brief["items"].append(dict(ref=f"N{len(brief['items'])+1}", **item))
            if len(selected)==2:
                break
    if review:
        shortlist = []
        for s, articles in material.items():
            if s in disputed or len({r["direction"] for r in articles})!=1:
                continue
            shortlist.append(min(articles,key=lambda r:(not r["kind"].startswith("公告"),r["document_id"])))
        shortlist.sort(key=lambda r:(r["direction"]!="exclude",r["symbol"]))
        brief["stock_evidence_total"] = len(shortlist)
        brief["stock_evidence"] = [dict(ref=f"E{i}",**r) for i,r in enumerate(shortlist[:24],1)]
    return brief
