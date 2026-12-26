"""Independent daily-close simulations using the existing CUFEL strategy and account rules."""
import argparse
import json
from datetime import date
from functools import lru_cache
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from daily_inputs import ROOT, OUTPUT, START, END, csi300_members
sys.path.insert(0,str(ROOT/"submission"))
from allocation import OF1
from portfolio_book import propose, event_targets, settle, risk_cap, totals, split_shares
sys.path.insert(0,str(ROOT/"strategies/dividend_enhancement"))
from upstream.backtest import DividendBacktest, _deadline, DIV_WIN, DIV_MIN_PERIODS, DIV_THRESHOLD, DIV_EVT_MAX, BETA_MIN


@lru_cache(maxsize=100)
def statement(kind,period):
    path=ROOT/f"out/dividend_inputs/{kind}_{period}.parquet"
    if not path.exists():
        path=OUTPUT/f"early_statements/{kind}_{period}.parquet"
    frame=pd.read_parquet(path)
    frame=frame.loc[frame.Typrep.eq("A")].copy()
    frame["Stkcd"]=frame.Stkcd.astype(str).str.zfill(6)
    # CUFEL can list several amendment dates. A malformed nonempty date is never usable.
    def available(x):
        if pd.isna(x) or not str(x).strip():
            return pd.Timestamp(_deadline(period))
        dates=pd.to_datetime(str(x).split(","),errors="coerce")
        return dates.max() if dates.notna().all() else pd.Timestamp.max
    frame["DeclareDate"]=frame.DeclareDate.map(available)
    return frame.sort_values("DeclareDate",na_position="first")


@lru_cache(maxsize=1)
def historical():
    frame=pd.read_parquet(OUTPUT/"early_statements/baostock_quarters.parquet")
    frame["pub_date"]=pd.to_datetime(frame.pub_date)
    return frame.set_index(["stat_date","stock_code"]).sort_index()


def fundamentals(t):
    prior=t.date()
    p=max(q for y in (prior.year-1,prior.year) for m,d in [(3,31),(6,30),(9,30),(12,31)]
          if _deadline(q:=date(y,m,d))<=prior)
    def read(kind,period):
        f=statement(kind,period)
        f=f.loc[f.DeclareDate.le(t)].drop_duplicates("Stkcd",keep="last").set_index("Stkcd")
        return f.filter(regex="^[AB]00").apply(pd.to_numeric,errors="coerce")
    def supplement(period):
        if str(period) not in historical().index.levels[0]:
            return pd.DataFrame(columns=["net_profit","revenue","net_profit_margin","eps_ttm"])
        v=historical().loc[str(period)]
        return v.loc[v.pub_date.le(t)]
    def income(period):
        f=read("inc",period)
        if period.year>=2024:
            return f
        v=supplement(period)
        # Quarterly net margin is cumulative net profit / cumulative operating revenue.
        # A rounded zero cannot be inverted. Do not mix subsequent restatements into earlier months.
        sales=v.revenue.combine_first(v.net_profit/v.net_profit_margin.replace(0,np.nan))
        return f.combine_first(pd.DataFrame({"B002000000":v.net_profit,"B001100000":sales.where(sales>0)}))
    a,b,fy=[income(d) for d in (p,p.replace(year=p.year-1),date(p.year-1,12,31))]
    eq=read("bal",p)["A003000000"]
    def ttm(k):
        return a[k] if p.month==12 else a[k]+fy[k]-b[k]
    eps=ttm("B003000000")
    if p.year<=2024:
        eps=eps.combine_first(supplement(p).eps_ttm)
    return p,[{p:s} for s in [eps,ttm("B002000000"),
        a.B001100000/b.B001100000-1,a.B002000000/b.B002000000-1,eq]]


def dividend_candidates(panel,indices,pools):
    days=pd.to_datetime(panel["dates"]); symbols=panel["codes"]
    def frame(key):
        return pd.DataFrame(panel[key],index=days,columns=symbols)
    raw,pre,prev,upper=map(frame,("raw","reference","prev","limit_up"))
    ret=raw/pre.where(pre>0)-1
    div=ret-(raw/prev.where(prev>0)-1)
    div=div.mask((div<=DIV_THRESHOLD)|(div>DIV_EVT_MAX),0.)
    market=indices["SH000300"].pct_change(fill_method=None)
    meta=pd.read_parquet(ROOT/"data/minute/2025-01-01_2026-11-12/metadata/securities.parquet").set_index("symbol")
    listing=pd.to_datetime(meta.listing_start_date,errors="coerce").astype("datetime64[ns]").reindex(symbols)
    permitted=~pd.Index(symbols).str.startswith(("4","8","68","9"))
    result=[]
    for i,d in enumerate(days):
        if not pd.Timestamp(START)<=d<=pd.Timestamp(END) or d.month==days[i-1].month:
            continue
        t=days[i-1]
        r=ret.iloc[i-252:i].astype(float)
        assert len(r)==252
        m=market.reindex(r.index); assert m.notna().all()
        prod=r.mul(m,axis=0)
        beta=((prod.mean()-r.mean()*m.mean())/m.var(ddof=0)).where(prod.count()>=BETA_MIN)
        dy=div.iloc[i-1-DIV_WIN+1:i].sum(min_count=DIV_MIN_PERIODS)
        current=raw.iloc[i-1]
        band=upper.iloc[i-1]/pre.iloc[i-1]
        st=band.between(1.02,1.08)&pd.Index(symbols).str.startswith(("60","00"))
        p,factors=fundamentals(t)
        for pool in pools:
            mature=(listing.to_numpy("datetime64[D]") <= np.datetime64(t.date())-np.timedelta64(250,"D"))
            active=panel[pool][i-1]&permitted&mature&~st.to_numpy()&current.notna().to_numpy()
            names=list(symbols[np.asarray(active)])
            valued=set(pd.concat([x[p] for x in factors],axis=1).replace([np.inf,-np.inf],np.nan).dropna().index)
            low,val=DividendBacktest().select(t,names,current,dy,beta,*factors,[p])
            result.append(dict(date=str(d.date()),signal_date=str(t.date()),pool=pool,eligible=len(names),
                financial_complete=len(set(names)&valued),period=str(p),low=",".join(low),value=",".join(val)))
    return pd.DataFrame(result)


def simulate(strategy,pool,panel,signals,*,output_dir=None,portfolio_policy=None):
    dates,stocks=panel["dates"],panel["codes"]
    lookup={s:i for i,s in enumerate(stocks)}
    cash=1_000_000.
    last_nav=cash
    book={}
    nav=[]; fills=[]; positions=[]; corporate=[]
    referenced_option=0
    for i,day in enumerate(dates):
        if day<START or day>END:
            continue
        prior=dates[i-1]
        opening=totals(book)
        if portfolio_policy is not None:
            # Freeze stock selection and weights on the prior close, before reading today's bar.
            portfolio=portfolio_policy(i-1,dict(opening),last_nav)
        held=np.array([lookup[s] for s in opening],dtype=int)
        raw,ref=panel["raw"][i],panel["reference"][i]
        adjustment=0.; unlocked=opening.copy(); action_fee=0.
        if day=="2025-04-17":
            referenced_option=opening.get("601028",0)
        for j in held:
            s=stocks[j]; q=opening[s]; old=panel["prev"][i,j]; value=0.; qty=0; reason=""
            if day=="2025-05-09" and s=="601028" and referenced_option:
                # 16 April record date, exercise 17–23 April, allow five working days for payout.
                assert q==referenced_option
                qty=-q; value=q*13.20; action_fee=value*.00075;reason="cash_option"
            elif s in panel["delist"] and day>=panel["delist"][s]:
                qty=-q;reason="delist_no_observable_recovery"
            elif np.isfinite(raw[j]) and np.isfinite(ref[j]) and np.isfinite(old):
                value=q*(float(old)-float(ref[j]));reason="reference_cash"
                event=panel["bonus"].get((day,s))
                if event is not None:
                    ratio,per_share=event
                    if abs((old-per_share)/(1+ratio)-ref[j])<=max(.021,ref[j]*.003):
                        exact=q*ratio
                        qty=int(np.floor(exact/100+1e-7))*100
                        value=q*per_share+(exact-qty)*float(raw[j])
                        reason="bonus_and_cash"
            if qty>0:
                allocation=split_shares(qty,{k:v[s] for k,v in book.items() if s in v})
                for k,v in allocation.items(): book[k][s]+=v
            if qty<0:
                for sleeve in book.values(): sleeve.pop(s,None)
                unlocked.pop(s,None)
            if qty or abs(value)>.000001:
                corporate.append((day,s,reason,qty,value,action_fee if reason=="cash_option" else 0))
            adjustment+=value
        before=totals(book)
        cash+=adjustment
        cash-=action_fee
        mark=panel["marks"][i]
        equity=cash+sum(q*float(mark[lookup[s]]) for s,q in before.items())
        assert equity>0
        members=panel[pool][i-1]
        rank={}; weights={}; candidates=[]; div_month=False
        budgets={strategy:1.}
        missing=False
        if portfolio_policy is not None:
            weights={"unified":portfolio["weights"]}
        elif strategy=="of1":
            budgets=dict.fromkeys(OF1,.2)
            for k in OF1:
                key=f"{prior}_{k[4:]}"
                if key not in signals:
                    missing=True
                    break
                ids=signals[key]
                ids=ids[members[ids]]
                # Top 55 covers newcomers. Keep full relative rank among all incumbents.
                watch=np.array([lookup[s] for s in book.get(k,{})],dtype=int)
                keep=np.isin(ids,watch); keep[:55]=True
                rank[k]=",".join(stocks[ids[keep]])
        elif strategy=="master":
            selected=signals.loc[(prior,pool),"stocks"].split(",")
            assert len(set(selected))==30 and all(members[lookup[s]] for s in selected)
            weights={"master":dict.fromkeys(selected,1/30)}
        else:
            div_month=day[:7]!=prior[:7]
            if div_month:
                row=signals.loc[(day,pool)]
                candidates=list(dict.fromkeys(s for xs in (row.low,row.value) for s in xs.split(",") if s))
        yesterday_up=[s for s in before if panel["has"][i-1,lookup[s]] and panel["trade"][i-1,lookup[s]]
                      and not panel["buy"][i-1,lookup[s]]]
        opened=[s for s in yesterday_up if panel["buy"][i,lookup[s]]]
        events={s:{"action":"exclude"} for s in before if not members[lookup[s]]}
        if portfolio_policy is not None:
            events={}  # Ineligible incumbents are phased out within the daily five-exit limit.
        plan=SimpleNamespace(trade_date=day,active_since=day,budgets=budgets,rankings=rank,targets=weights,
                dividend_monthly=div_month,dividend_candidates=candidates,yesterday_up=yesterday_up,stock_events=events)
        if portfolio_policy is not None:
            plan.unified_carry=portfolio["carry_only"]
        needed=set(before)|set(candidates)|set(weights.get("master",{}))|set(weights.get("unified",{}))
        for names in rank.values():
            needed.update(names.split(","))
        quotes={s:float(mark[lookup[s]]) for s in needed if np.isfinite(mark[lookup[s]]) and mark[lookup[s]]>0}
        status={s:(bool(panel["buy"][i,lookup[s]]),bool(panel["sell"][i,lookup[s]])) for s in needed}
        account=SimpleNamespace(equity=equity,positions={s:SimpleNamespace(quantity=q,sellable_quantity=unlocked[s]) for s,q in before.items()})
        desired=book; target=before
        if not missing:
            bases={s:float(ref[lookup[s]]) for s in candidates if np.isfinite(ref[lookup[s]])}
            desired=propose(plan,book,account,quotes,status,opened,bases)
            desired,target,_=event_targets(desired,account,quotes,status,risk_cap(.98,equity,last_nav),events,
                                           retain_lots=portfolio_policy is not None and portfolio.get("retain_lots") is True)
        fees=turnover=0.
        changes={s:target.get(s,0)-before.get(s,0) for s in set(target)|set(before)}
        for s,q in sorted(changes.items(),key=lambda kv:(kv[1]>0,kv[0])):
            if not q:
                continue
            assert q%100==0 and status[s][0 if q>0 else 1] and np.isfinite(raw[lookup[s]])
            price=quotes[s]; value=q*price; fee=abs(value)*(.00025 if q>0 else .00075)
            cash-=value+fee; fees+=fee; turnover+=abs(value)
            fills.append((day,prior,s,q,price,fee))
        assert cash>=-.01
        book=settle(book,desired,target)
        last_nav=cash+sum(q*quotes[s] for s,q in target.items())
        assert abs(last_nav-(equity-fees))<.02 and totals(book)==target
        positions.extend((day,s,q,quotes[s]) for s,q in sorted(target.items()))
        nav.append((day,last_nav,cash,len(target),fees+action_fee,turnover,adjustment,missing,
                    int(sum(q>0 for q in changes.values())),int(sum(q<0 for q in changes.values()))))
    dest=OUTPUT/strategy/pool if output_dir is None else output_dir
    dest.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(nav,columns=["date","equity","cash","holdings","fees","turnover","action_cash","missing_signal","buys","sells"]).to_csv(dest/"daily.csv",index=False)
    pd.DataFrame(fills,columns=["date","signal_date","symbol","net_quantity","price","fee"]).to_csv(dest/"fills.csv",index=False)
    pd.DataFrame(positions,columns=["date","symbol","shares","mark"]).to_csv(dest/"positions.csv",index=False)
    pd.DataFrame(corporate,columns=["date","symbol","event","share_change","cash","fee"]).to_csv(dest/"actions.csv",index=False)
    print(strategy,pool,len(nav),last_nav,len(fills),flush=True)


def load_panel(include_csi300=False):
    with np.load(OUTPUT/"daily_panel.npz") as z:
        panel={k:z[k] for k in z.files}
    if include_csi300:
        panel["csi300"] = csi300_members(panel)
    panel["codes"]=np.array([s[2:] for s in panel["stocks"]])
    panel["marks"]=pd.DataFrame(panel["raw"]).ffill().to_numpy()
    sec=pd.read_parquet(ROOT/"data/minute/2025-01-01_2026-11-12/metadata/securities.parquet").dropna(subset=["listing_end_date"])
    panel["delist"]={str(s):str(d)[:10] for s,d in zip(sec.symbol,sec.listing_end_date)}
    events=pd.read_csv(OUTPUT/"bonus_events.csv",dtype={"SECURITY_CODE":str})
    events=events.loc[events.NOTICE_DATE<=events.EX_DIVIDEND_DATE].copy()
    events["day"]=events.EX_DIVIDEND_DATE.str[:10]
    grouped=events.groupby(["day","SECURITY_CODE"])[["BONUS_IT_RATIO","PRETAX_BONUS_RMB"]].sum()/10
    panel["bonus"]={k:tuple(v) for k,v in grouped.iterrows()}
    return panel


def main(csi300_only=False):
    pools = ("csi300",) if csi300_only else ("all_a","csi1000")
    panel=load_panel(csi300_only)
    indices=pd.read_csv(OUTPUT/"indices.csv",index_col="date",parse_dates=True)
    div=dividend_candidates(panel,indices,pools)
    suffix = "_csi300" if csi300_only else ""
    div.to_csv(OUTPUT/f"dividend_monthly{suffix}.csv",index=False)
    master=pd.read_csv(OUTPUT/f"master{suffix}.csv").set_index(["date","pool"])
    with np.load(OUTPUT/"of1_ranks.npz") as of1:
        for pool in pools:
            for key,scores in [("dividend",div.set_index(["date","pool"])),("master",master),("of1",of1)]:
                simulate(key,pool,panel,scores)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csi300",action="store_true",help="Replay the three CSI 300 accounts")
    main(parser.parse_args().csi300)
