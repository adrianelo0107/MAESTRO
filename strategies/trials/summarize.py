"""Join the existing GRU/index series, report annual metrics and plot primary NAV."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"
LABELS = {"ls":"多空","same_half":"同信号半仓多头","same_full":"同信号全仓多头",
          "retrained":"多头重训","gru":"1 号 GRU","csi300":"沪深 300"}


def metrics(nav):
    r = nav.pct_change().dropna()
    sd = r.std()
    return dict(CR=nav.iat[-1]/nav.iat[0]-1, AR=(nav.iat[-1]/nav.iat[0])**(252/len(r))-1,
                SR=np.sqrt(252)*r.mean()/sd if sd>1e-12 else np.nan,MDD=(1-nav/nav.cummax()).max())


def main():
    ref = ROOT.parent
    gru = pd.read_csv(ref/"cross_sectional_factorvae/results/gru_lots_nav.csv",index_col="date").nav
    index = pd.read_csv(ref/"cross_sectional_gru/results/annual_nav.csv",index_col="date").csi300
    pd.testing.assert_index_equal(gru.index,index.index)
    assert (gru.index[0],gru.index[-1])==("2024-01-02","2026-11-12")
    all_stats = []
    for seed in (0,23,47):
        folder = ROOT/(f"seed{seed}/results" if seed else "results")
        accounts = pd.read_csv(folder/"daily_accounts.csv")
        nav = accounts.pivot(index="date",columns="strategy",values="nav")
        pd.testing.assert_index_equal(gru.index,nav.index)
        nav = nav.assign(gru=gru,csi300=index)
        for period,mask in [("全期",np.ones(len(nav),bool))]+[(year,nav.index.str.startswith(year)) for year in ("2024","2025","2026")]:
            pos = np.flatnonzero(mask)
            block = nav.iloc[max(0,pos[0]-1):pos[-1]+1]
            ret = block.pct_change().dropna()
            market = ret.csi300
            def residual(x):
                return x - x.cov(market)/market.var()*market
            for key in nav:
                if seed and key in ("gru","csi300"):
                    continue
                values = metrics(block[key])
                sub = accounts[(accounts.strategy==key)&(accounts.date.isin(nav.index[mask]))]
                gross = sub.long_value + sub.short_value
                account = accounts[accounts.strategy==key].set_index("date")
                held = (account.long_value+account.short_value).shift(1,fill_value=0)>0
                exposed_dates = ret.index.intersection(held.index[held])
                exposed = ret.loc[exposed_dates]
                all_stats.append(dict(seed_offset=seed,period=period,strategy=key,**values,
                    corr_gru=ret[key].corr(ret.gru) if ret[key].std()>1e-12 else np.nan,
                    corr_gru_holding_days=exposed[key].corr(exposed.gru) if len(exposed)>2 else np.nan,
                    corr_gru_market_adjusted=residual(ret[key]).corr(residual(ret.gru))
                      if residual(ret[key]).std()>1e-12 else np.nan,
                    active_closes=int((gross>0).sum()) if len(sub) else None,
                    mean_gross_weight=(gross/(sub.nav*1e6)).mean(),fees=sub.fee.sum() if len(sub) else None))
        if not seed:
            nav.to_csv(OUT/"daily_nav.csv")
            plot(nav)
    stats = pd.DataFrame(all_stats)
    stats.to_csv(OUT/"metrics.csv",index=False)
    gap = stats[stats.period=="全期"].pivot(index="seed_offset",columns="strategy",values="CR")
    for case in ("same_half","same_full","retrained"):
        gap[case+"_minus_ls_pp"] = 100*(gap[case]-gap.ls)
    gap.to_csv(OUT/"seed_comparison.csv")
    yearly = stats[(stats.seed_offset==0)&~stats.strategy.isin(["gru","csi300"])].copy()
    print(yearly[["period","strategy","CR","AR","SR","MDD","active_closes","fees"]].round(4).to_string(index=False))
    print(gap.round(4).to_string())


def plot(nav):
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Noto Sans CJK SC","DejaVu Sans"]})
    palette={"ls":"#273e65","same_half":"#bc6327","same_full":"#8a4c83","retrained":"#12665d","gru":"#175299","csi300":"#657966"}
    fig,axes=plt.subplots(2,1,figsize=(10.5,7.0),sharex=True,layout="constrained")
    dates=pd.to_datetime(nav.index)
    for ax,keys,title in zip(axes,[["ls","same_half","same_full"],["retrained","gru","csi300"]],
                             ["同一多空信号下，取消空头的影响","多头重训、1 号 GRU 与市场"]):
        for key in keys:
            ax.plot(dates,nav[key]/nav[key].iat[0]-1,lw=1.6,color=palette[key],
                    linestyle="--" if key=="csi300" else "-",label=LABELS[key])
        ax.legend(loc="upper left",frameon=False,ncol=3)
        ax.set_title(title,loc="left",fontsize=12)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_ylabel("累计收益率")
        ax.grid(axis="y",alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
    axes[-1].set_xlim(dates[0],dates[-1])
    axes[-1].set_xticks([dates[0],*pd.date_range("2024-07-01","2026-07-01",freq="2QS-JAN"),dates[-1]])
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    fig.savefig(OUT/"returns.png",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    main()
