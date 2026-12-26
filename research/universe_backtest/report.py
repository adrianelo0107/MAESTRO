"""Independently reconcile transactions and corporate actions, then build comparable results."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from daily_inputs import ROOT,OUTPUT,START,END,OF1_PATTERN,csi300_members

DEST=Path(__file__).resolve().parent/"results"
POOLS={"all_a":("沪深全 A","000985","中证全指"),"csi1000":("中证 1000","000852","中证 1000 指数")}
NAMES={"of1":"OF1","dividend":"红利增强","master":"MASTER","benchmark":"市场基准"}
PERIODS={"全期":(START,END),"2024":(START,"2024-12-31"),"2025":("2025-01-01","2025-12-31"),
         "2026截至11月12日":("2026-01-01",END),"2025至2026":("2025-01-01",END)}

def stats(level,initial):
    x=np.r_[initial,level.to_numpy()]
    r=x[1:]/x[:-1]-1
    total=x[-1]/x[0]-1
    return dict(days=len(r),CR=total,AR=(1+total)**(252/len(r))-1,
                SR=r.mean()/r.std(ddof=1)*np.sqrt(252),MDD=float((1-x/np.maximum.accumulate(x)).max()))

def validate(pool,key,z,di,si,dates,*,account_dir=None):
    path=OUTPUT/key/pool if account_dir is None else account_dir
    d=pd.read_csv(path/"daily.csv").set_index("date")
    t=pd.read_csv(path/"fills.csv",dtype={"symbol":str})
    p=pd.read_csv(path/"positions.csv",dtype={"symbol":str})
    a=pd.read_csv(path/"actions.csv",dtype={"symbol":str})
    assert list(d.index)==list(dates) and len(d)==692 and d.cash.min()>=-.005
    dc=di.get_indexer(t.date);sc=si.get_indexer(t.symbol); buy=t.net_quantity>0
    assert (sc>=0).all() and np.array_equal(t.signal_date,di[dc-1]) and (t.net_quantity%100==0).all()
    assert z[pool][dc[buy]-1,sc[buy]].all()
    assert z["buy"][dc[buy],sc[buy]].all() and z["sell"][dc[~buy],sc[~buy]].all()
    assert np.allclose(z["raw"][dc,sc],t.price,atol=1e-6)
    assert np.allclose(abs(t.net_quantity)*t.price*np.where(buy,.00025,.00075),t.fee)
    def series(v):return v.reindex(d.index,fill_value=0)
    fees=series(t.groupby("date").fee.sum())+series(a.groupby("date").fee.sum())
    assert np.allclose(fees,d.fees,atol=1e-6)
    flows=series((t.price*t.net_quantity).groupby(t.date).sum())
    corporate_cash=series(a.groupby("date").cash.sum())
    assert np.allclose(corporate_cash,d.action_cash,atol=1e-5)
    assert np.allclose(1e6+(-flows-fees+corporate_cash).cumsum(),d.cash,atol=.005,rtol=0)
    assert np.allclose(d.cash+series((p.shares*p.mark).groupby(p.date).sum()),d.equity,atol=.005,rtol=0)
    assert not p.duplicated(["date","symbol"]).any() and p.shares.gt(0).all() and p.shares.mod(100).eq(0).all()
    delta=pd.concat([t.set_index(["date","symbol"]).net_quantity,a.set_index(["date","symbol"]).share_change])
    changed=delta.groupby(level=[0,1]).sum().unstack(fill_value=0).reindex(d.index,fill_value=0).cumsum()
    observed=p.pivot(index="date",columns="symbol",values="shares").reindex(index=d.index,columns=changed.columns).fillna(0)
    assert np.array_equal(changed,observed)
    gone=a[a.event=="delist_no_observable_recovery"].copy()
    prev=p.set_index(["date","symbol"]).mark
    gone["last_mark_value"]=[-r.share_change*prev.loc[(di[di.get_loc(r.date)-1],r.symbol)] for r in gone.itertuples()]
    audit=dict(strategy=key,pool=pool,days=len(d),fills=len(t),missing_dates=list(d.index[d.missing_signal]),
               min_cash=float(d.cash.min()),delist_events=len(gone),writeoff_value=float(gone.last_mark_value.sum()),
               delisted=gone.symbol.tolist(),cash_options=int((a.event=="cash_option").sum()),
               bonus_events=int((a.event=="bonus_and_cash").sum()),avg_holdings=float(d.holdings.mean()))
    return d,audit

def main(include_csi300=False):
    dest=DEST/"three_pools" if include_csi300 else DEST
    dest.mkdir(parents=True,exist_ok=True)
    pools=dict(POOLS)
    assert hashlib.sha256((OUTPUT/"master.csv").read_bytes()).hexdigest()=="2050e55092be872afe8958e72f39622aab7e63e42cc93d0b5f31045843bdfab4"
    with np.load(OUTPUT/"daily_panel.npz") as archive:
        z={k:archive[k] for k in ("dates","stocks","all_a","csi1000","buy","sell","raw","trade","has")}
    if include_csi300:
        assert hashlib.sha256((OUTPUT/"master_csi300.csv").read_bytes()).hexdigest()=="b7bec2bf32284b8745bb6a5e02933ffb57e2f0c6bcea46ba37d019b7ce7adac5"
        z["csi300"]=csi300_members(z)
        pools={"all_a":POOLS["all_a"],"csi300":("沪深 300","000300","沪深 300 指数"),"csi1000":POOLS["csi1000"]}
    di=pd.Index(z["dates"]); si=pd.Index([s[2:] for s in z["stocks"]]);dates=di[(di>=START)&(di<=END)]
    eligible=(pd.DataFrame(z["trade"]).rolling(20,min_periods=20).sum().eq(20).to_numpy()
              & pd.Index(z["stocks"]).str.fullmatch(OF1_PATTERN))
    checked=0
    with np.load(OUTPUT/"of1_ranks.npz") as archive:
        keys=set(archive.files)
        for i,d in enumerate(di):
            if d+"_42" not in keys: continue
            good=np.flatnonzero(eligible[i])
            for seed in range(42,47):
                assert np.array_equal(np.sort(archive[f"{d}_{seed}"]),good)
            checked+=1
    assert checked==689
    bench=pd.read_csv(OUTPUT/"benchmark_closes.csv",index_col="date")
    if include_csi300:
        large_bench=pd.read_csv(OUTPUT/"benchmark_csi300.csv",index_col="date")
        pd.testing.assert_index_equal(bench.index,large_bench.index)
        bench=bench.join(large_bench)
    rows=[]; audits=[]; navs=pd.DataFrame(index=bench.index)
    for font in ("Microsoft YaHei","Noto Sans CJK SC","SimHei"):
        if font in {f.name for f in font_manager.fontManager.ttflist}:plt.rcParams["font.family"]=font;break
    plt.rcParams["axes.unicode_minus"]=False
    fig,axes=plt.subplots(1,len(pools),figsize=(17 if include_csi300 else 13,5.3),sharey=True)
    for ax,(pool,(poolname,code,bname)) in zip(axes,pools.items()):
        for key,color in zip(NAMES,["#137F83","#C77521","#6856AE","#3C4854"]):
            if key=="benchmark":
                level=bench[code]; start=level.iloc[0]; level=level.loc[dates];df=None
            else:
                df,audit=validate(pool,key,z,di,si,dates);audits.append(audit)
                level=df.equity;start=1e6
            nav=pd.concat([pd.Series([start],index=[bench.index[0]]),level])/start
            navs[f"{pool}_{key}"]=nav
            label=bname if df is None else NAMES[key]
            if include_csi300 and pool=="csi300" and key=="of1":
                label="OF1（全市场评分）"
            ax.plot(pd.to_datetime(nav.index),nav,color=color,lw=1.7 if key!="benchmark" else 1.5,
                    ls="-" if key!="benchmark" else "--",label=label)
            for period,(lo,hi) in PERIODS.items():
                use=level.loc[lo:hi]; prior=level.loc[level.index<use.index[0]]
                initial=prior.iloc[-1] if len(prior) else start
                row=dict(pool=pool,strategy=key,period=period,start=use.index[0],end=use.index[-1],**stats(use,initial))
                if df is not None:
                    part=df.loc[use.index]
                    row.update(fees=part.fees.sum(),mean_exposure=(1-part.cash/part.equity).mean(),end_equity=use.iloc[-1])
                rows.append(row)
        if include_csi300 and pool=="csi300":
            original=pd.read_csv(ROOT/"strategies/cross_sectional_of1/results/nav.csv",index_col="date").of1
            assert list(original.index)==list(dates)
            reference=pd.concat([pd.Series([1.],index=bench.index[:1]),original])
            ax.plot(pd.to_datetime(reference.index),reference,color="#A22D64",ls="-.",lw=1.8,
                    label="OF1（原回测）")
        ax.set_title(poolname,fontsize=14,loc="left",weight="bold");ax.grid(axis="y",alpha=.2)
        ax.set_xlim(pd.Timestamp(bench.index[0]),pd.Timestamp(END))
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1,7)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.spines[["top","right"]].set_visible(False);ax.legend(loc="upper left",ncol=2,fontsize=9,frameon=False)
    axes[0].set_ylabel("净值（期初 = 1）")
    fig.suptitle("三种策略独立回测 · 日度收盘净值",fontsize=16,weight="bold")
    fig.text(.5,.01,"2024-01-02 至 2026-11-12   |   策略已计交易费   |   虚线为各股票池价格指数   |   MASTER 的 2024 年为选模期",
             ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.96));fig.savefig(dest/("nine_nav.png" if include_csi300 else "six_nav.png"),dpi=175);plt.close(fig)
    navs.to_csv(dest/"nav.csv",index_label="date")
    summary=pd.DataFrame(rows)
    excess=summary.loc[summary.strategy.eq("benchmark")].set_index(["pool","period"]).CR
    summary["excess_pp"]=100*(summary.CR-[excess.loc[k] for k in zip(summary.pool,summary.period)])
    summary.to_csv(dest/"metrics.csv",index=False)
    if include_csi300:
        monthly=pd.concat([pd.read_csv(OUTPUT/f,dtype=str,keep_default_na=False)
                           for f in ("dividend_monthly.csv","dividend_monthly_csi300.csv")])
        monthly.sort_values(["date","pool"]).to_csv(dest/"dividend_monthly.csv",index=False)
    else:
        shutil.copyfile(OUTPUT/"dividend_monthly.csv",dest/"dividend_monthly.csv")
    q=(di>=START)&(di<=END)
    details=dict(accounts=audits,dates=[START,END],calendar_days=len(dates),of1_verified_signal_days=checked,
        master_control=json.loads((OUTPUT/"control.json").read_text()),
        directional_limit_coverage=float(z["has"][q][z["trade"][q]].mean()))
    (dest/"audit.json").write_text(json.dumps(details,indent=2,ensure_ascii=False),encoding="utf-8")
    print(summary.loc[summary.period.isin(["全期","2025至2026","2026截至11月12日"]),["pool","strategy","period","CR","AR","SR","MDD","fees","mean_exposure"]].round(4).to_string(index=False))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-csi300",action="store_true",help="Show all three universes together")
    main(parser.parse_args().include_csi300)
