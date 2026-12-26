![MAESTRO · 市场状态驱动的多策略智能投资系统](docs/slides/cover.png)

# MAESTRO

**三套策略共用一个 A 股账户。** 如果 OF1 要买入某只股票 1,000 股，MASTER 恰好要卖出 600 股，组合 Agent 会先合并两笔需求。在现金、持仓和交易限制都允许时，账户只需净买入 **400 股**。成交后，Agent 将股票重新分配到各策略的账本，供次日核算盈亏。

这是我们为中央财经大学 CUFEL Q-Star 课程开发的多策略投资系统。选股模型产生信号，Agent 根据市场状态分配预算、复核个股事件，执行模块统一处理整手、T+1、涨跌停和成交反馈。

**[路演图解](docs/overview.md) · [Agent 入口](submission/agent.py) · [四日联调记录](docs/team_replay.csv) · [回测方法](docs/results.md) · [运行与依赖](docs/setup.md)**

## 在本地试一次调仓

使用 Python 3.11 或更高版本。示例只用标准库和项目的组合执行代码，使用合成持仓和模拟成交，可以离线运行。

```bash
git clone https://github.com/adrianelo0107/MAESTRO.git
cd MAESTRO
python demo.py
python demo.py --cautious --loss 0.04
```

第二条示例模拟指数近 20 日下跌 4%、年化波动率为 25% 的情景。规则给出的股票仓位上限是 **70%**。模拟的谨慎判断将它调至 **65%**，盘中账户权益再较开盘下跌 4%，执行上限收紧至 **60%**。该案例中，单只股票合并后的目标仍在上限内。

## 三路信号怎样合成一份持仓

![OF1、MASTER 和红利增强汇入组合 Agent，输出账户目标并核对成交](docs/slides/architecture.png)

| 策略 | 模型看什么 | 怎样产生持仓意向 |
|---|---|---|
| [OF1](strategies/cross_sectional_of1) | 过去 20 个交易日的量价及因子信息，估计个股相对胜率 | 五个种子分别选前 50，每日每组最多计划换出 5 只 |
| [MASTER](strategies/cross_sectional_master) | 过去 8 日的个股和指数特征，预测随后四个交易日的区间收益 | 五个模型的截面百分位排名取平均，等权选前 30 |
| [红利增强](strategies/dividend_enhancement) | 估算股息率、市场贝塔、盈利能力和估值 | 每月首个交易日合并最多 5 只低贝塔股和 3 只价值股，按证券代码去重 |

### Agent 具体决定什么

1. **盘前分配预算。** 读取截至上一交易日的沪深 300 收益与波动、策略扣费后盈亏、实际仓位和候选重叠。策略从等预算出发，模型可以在两套策略间转移 5 个百分点，也可以维持原分配。[预算与风险判断](submission/allocation.py)
2. **复核个股。** 根据上一交易日可确认主体的新闻或公告转载标题，检查文档编号、日期和事件方向。严重负面事件可触发剔除，重大利好可将已有目标相对提高 20%。证据不足时沿用原目标。[材料筛选](submission/news.py) · [事件校验](submission/stock_events.py)
3. **合并执行与对账。** 10:00 检查红利持仓是否开板。14:50 汇总账户目标，应用单股 6% 上限和可卖量等限制，按 100 股整手下单。成交后按实际股数更新归属。[账户执行](submission/portfolio_book.py) · [损益归因](research/multi_strategy/performance.py)

## 四天的 Agent 联调

2026 年 11 月 2 日至 5 日，我们用历史分钟行情、三套策略的信号和大模型完成了 **4 个交易日的模拟回放**，记录到 207 笔逐股成交、0 次拒单。前 3 天维持等预算。第 4 天，Agent 把 5 个百分点从红利增强转给 OF1。

| 11 月 5 日 | OF1 | MASTER | 红利增强 | 现金 |
|---|---:|---:|---:|---:|
| 盘前策略预算 | 38.33% | 33.33% | 28.33% | — |
| 收盘实际占账户净值 | 23.83% | 17.79% | 19.37% | 39.01% |

当日股票仓位上限为 85%。合并重叠持仓、应用调仓规则与成交约束后，账户实际持股 71 只，股票仓位为 60.99%。[逐日预算、持仓与费用](docs/team_replay.csv)

## 各策略独立回测

下图展示 **三套选股策略各自运行** 的结果。2024 年 1 月 2 日至 2026 年 11 月 12 日共 692 个交易日。上面的 Agent 联调仅覆盖四天，长期组合表现需另行评估。

![三套独立策略的累计收益、年化收益、夏普比率与最大回撤](docs/slides/performance.png)

OF1 和 MASTER 同时下跌的 249 个交易日中，红利增强有 70 天上涨。红利股在部分下跌日提供了缓冲。组合效果仍取决于仓位、换手和费用。后续的 OF1 与红利增强双策略实验里，排名等权组合全期夏普为 **0.983**，原版红利增强为 **1.343**。[复算展示数据](docs/results.md) · [双策略实验](research/multi_strategy/双策略组合优化.md)

## 代码导航

| 目录 | 内容 |
|---|---|
| [submission](submission) | CUFEL Agent 生命周期、模型提示词、市场规则、个股复核和统一账户 |
| [research/multi_strategy](research/multi_strategy) | 盘前信号、跨日回放、收益归因、Top30/Drop5 和均值–方差实验 |
| [research/universe_backtest](research/universe_backtest) | 沪深全 A、沪深 300、中证 1000 三股票池的日频回测与账本校验 |
| [strategies](strategies) | 三套路演策略，以及 GRU、FactorGCL、FactorVAE 和 TRIALS 的研究实现 |
| [FinAgent](FinAgent) | 早期 A 股多模态交易 Agent 适配，独立于 MAESTRO 组合执行流程 |

公开版包含源码、合成示例、回测汇总、归一化净值和路演图解。课程 SDK、授权行情、新闻原文、训练权重与个人配置由运行者在本地准备。[数据与依赖说明](docs/setup.md) · [第三方来源与许可](THIRD_PARTY.md)
