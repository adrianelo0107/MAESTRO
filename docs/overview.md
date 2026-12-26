# MAESTRO 路演图解

[返回项目首页](../README.md) · [运行离线示例](../demo.py) · [核对回测口径](results.md)

## 一个账户如何接收三套信号

![三套策略与组合 Agent 的分工](slides/architecture.png)

## 每日选股与每月选股

![OF1 和 MASTER 的目标、输入、建模和持仓方式](slides/models.png)

![红利增强的低贝塔组与价值组](slides/dividend.png)

## 三种策略单独运行时的表现

![三策略独立回测](slides/performance.png)

![红利增强与两种进攻策略的日收益相关性](slides/correlation.png)

图中“样本外”从 2025 年首个交易日开始，剔除了 MASTER 用于选择训练轮次的 2024 年。相关系数以同一交易日的扣费后收益计算。[指标复算脚本](verify_results.py)

## 资金预算、模型判断与合并订单

![盘前检查、资金分配、订单合并与成交核算](slides/allocation.png)

图中的两笔意向相互抵消 600 股，最终净买入 400 股。盘前第一轮模型调用评估策略预算和风险，第二轮才结合新闻标题核查具体公司。程序只接受符合约束的结构化结果。

![市场状态与股票仓位上限](slides/risk.png)

## 从开盘账本到成交确认

![盘前检查、10 点开板检查、14 点 50 分统一下单及成交反馈](slides/execution.png)

如果已有持仓受 T+1、停牌或跌停限制，执行器先保留无法卖出的数量，再计算剩余可买额度。收盘归因按实际成交核对，拒单后沿用旧持股归属。[执行与账本代码](../submission/portfolio_book.py)
