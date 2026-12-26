# CUFEL-Q 年度 FactorGCL 截面选股

每天收盘后，FactorGCL 用沪深全 A 股票构建当日的行业图和隐藏因子图，输出每只股票的收益预测，再在当日沪深 300 历史成分中按 5 日预测选出 Top 30。组合在次日收盘等权建仓，每天轮换一个资金批次，每批持有 5 个交易日。买卖各收 0.05%，沿用 1 号 GRU 的涨跌停、停牌、受阻订单及到期处理。同一账户跨年连续记账。[投资曲线与实测指标](回测结果.md)

## 模型与数据

`upstream/` 保存 FactorGCL-Replication 的模型源码和配置，提交为 `a50dedbddcaaf7969aacce4f81d2f350dfc7a9ba`。迁移代码直接调用该版本的双层 GRU、末态批归一化、行业与隐藏因子超图、个股残差、独立未来编码器及对比损失。对比学习使用未来 20 个交易日的残差，只在训练阶段计算。每日一次完整截面更新，对比温度 0.1、权重 0.1、32 个隐藏因子。源代码的许可与论文署名见 [NOTICE](upstream/NOTICE)。

两个策略共享五个日频字段（最高、开盘、最低、收盘、成交量），使用 60 个交易日窗口，要求当日有有效报价且至少 48 日有效。历史和未来两个分支分别用各自窗口末日复权收盘及有效日平均成交量做归一化。这样移植后的 FactorGCL 输入由原版六维改为五维。四个输出期限均使用 `close[t+1+h] / close[t+1] − 1`，训练时按当日有效股票截面标准化。每日选股仅用 5 日分数。

先验行业来自申万历次股票分类中的二级代码。每项变动在计入时间和更新时间均已到达后的首个收盘生效。来自较早本地快照的历史记录和申万研究站新版文件共同保留曾公开的旧归属，避免将后续修订套回早期。跨版本共出现 190 个行业代码，模型对各行业共用传播权重。当日归属未知的股票保留在隐藏因子图，行业图中的权重为零。回放基于文件记载的时间，早期缺少逐日原始发布快照。[申万个股行业历史文件](https://www.swsresearch.com/swindex/pdf/SwClass2021/StockClassifyUse_stock.xls)

2024、2025 的价量来自原日线面板。2026 年使用本地分钟行情聚合的沪深全 A 日线，并用 2025 年末的 59 个分钟聚合交易日预热。回测使用 Qlib 的逐日沪深 300 成分与复权因子。真实课程接口在盘前按历史日线和复权因子生成同类型计划，执行由上层 Agent 管理。

## 年度切分

| 测试年 | 全 A 训练年 | 验证年 |
|---|---|---|
| 2024 | 2018–2022 | 2023 |
| 2025 | 2019–2023 | 2024 |
| 2026（至 11 月 12 日） | 2020–2024 | 2025 |

每年独立初始化，用 5 个训练年拟合 0.1%/99.9% 特征裁剪边界及模型。训练与验证各留出末尾 21 个交易日兑现最长标签。随机种子 0，Adam 学习率 0.001，每轮按四个期限的全市场验证 IC 均值选择权重，最多 100 轮，连续 20 轮无提升即停。选中权重从测试年首个信号日起生效。

## 在课程 Agent 中调用

```python
from strategies.cross_sectional_factorgcl.cufel_factor import plan_daily_cohort

cohort = plan_daily_cohort(context, strategy_budget=0.40)
```

`cohort` 给出 30 个标的、入场和计划退出日期以及新批次权重。上例新批预算为总资金的 8%。已有独立批次账本时可用 `rollover_weight` 传入到期批次实际可用权重。课程推理用 NumPy，按批读取行情和编码，收齐当日全部有效股票后统一计算图传播。课程交易时刻与回测假设的次日收盘成交存在差异。

从本目录运行已配置的研究接口示例：

```powershell
../../.venv/Scripts/python.exe score_cufel.py --entry-date 2026-11-12 --budget 0.40
```

## 复现

1. 按 [GRU 复现说明](../cross_sectional_gru/README.md) 准备日线、分钟、交易边界、沪深 300 基准和年度 GRU 对照结果。项目附有本轮行业生效事件表 `industry_events.csv`。若要从原始文件复核，在本目录运行 `python industry.py <本地历史分类.xls> <新版分类.xls>`。
2. 用本地研究环境运行 `prepare_minutes.py <Qlib中国行情目录>`，生成含预热期的全市场分钟聚合面板，脚本会逐条核对沪深 300 与 1 号 GRU 的输入。
3. 在 Linux GPU 服务器保留相邻的两个策略目录。从 FactorGCL 目录运行 `python train_annual.py ../cross_sectional_gru/artifacts/panel.npz fits`。同一输出目录支持按已提交的 epoch 续训。返回 `fits/inputs.json` 和各年份的 `weights.npz`、`selection.json`、`complete.json` 到本地 `models/`。原始训练日志和优化器检查点保存在服务器。
4. 在含 PyTorch、NumPy、pandas、PyArrow、Matplotlib 的本地环境运行 `backtest.py`。它使用原模型只读历史的前向计算，在每年首末信号日与课程 NumPy 实现交叉检查。逐日净值、三者同图、年度与季度指标、预测相关系数、行业覆盖和每批名单在 `results/`。
