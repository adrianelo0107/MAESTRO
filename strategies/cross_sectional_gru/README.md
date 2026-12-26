# CUFEL-Q 日频 GRU 截面选股

本策略是多策略 Agent 的一个选股模块。模型在收盘后给股票打分，盘前规划器可以调用它生成下一交易日的新持仓批次。三套模型分别在沪深全 A、CSI300、CSI800 上独立训练，每套输出 1、5、10、20 个交易日的四组分数。实测结果见 [回测结果](回测结果.md)。

**1 号 GRU 策略采用年度重训。** 每个测试年使用此前 5 个训练年和紧邻测试年的 1 个完整验证年，直接使用验证 IC 最高一轮的权重。课程命令行和 `prepare_daily` 按信号日年份读取 `models/annual/<年>/weights.npz`。每天用 5 日预测在当日沪深 300 成分中选 Top 30，下一交易日收盘等权买入，分批持有 5 日。跨年继续执行已有批次的到期计划。[选定配置](selected_strategy.json) · 年度模型记录

## 数据与训练口径

| 项目 | 本次设置 |
|---|---|
| 原模型 | `GRU-Replication`，提交 `3adc449147a14e5d7226f21414e8d8faff0d19b4`。模型、评估函数及上游代码先复制到 `upstream/`，21 个源码、说明与许可证文件已与来源逐文件比对。新入口直接导入原 FinancialGRU |
| 输入 | 指定 RiceQuant 前复权日线文件中的高、开、低、收、成交量。原模型的第六项 VWAP 输入也已去掉，避免将不同复权口径的成交额与量相除。GRU 为两层、每层 32 单元、无 dropout，四个输出共享线性层 |
| 时间 | 60 个交易日窗口，至少 48 日有效且信号当日有效。OHLC 除以信号日收盘价，成交量除以窗口有效日均量。用训练股池和训练信号日抽样 20 万个有效窗口位置估计 0.1%/99.9% 分位数；裁剪后缺失填零 |
| 标签 | 在信号日 `t` 给出预测，`r_h = close[t+1+h] / close[t+1] − 1`。偏移沿统一交易日历计算，两个端点需有有效成交。每个预测期在当日有效股票内做截面标准化，训练损失为有效元素的 MSE。评分候选只依赖信号日当时的历史与成分 |
| 单折 | 2018–2022 年训练、2023 年验证、2024–2025 年测试。2017-10-10 起的行情用于预热。训练与验证的最后 21 个交易日只用于兑现标签。实际训练信号 1,194 天，验证 221 天，测试 485 天，末端各期限按可兑现端点评价 |
| 训练 | 原设定 seed 0、Adam、学习率 0.001、每个日期完整截面更新一步、打乱日期，至多 100 轮。按验证集四个期限的日均 IC 的平均值选 checkpoint，连续 20 轮未改善则停止 |
| 数据范围 | 原文件最晚 2025-12-31。代码范围为沪市 6 开头和深市 0/3 开头，报价档包含 5,499 个证券代码，无北交所行情。成分资格与当日有效行情会进一步缩小当日股票池 |
| 指数范围 | Qlib 2026-11-15 版本的 CSI300、CSI800 历史成分闭区间，按信号日使用。入池前行情可预热窗口，退池后行情可用于存量持仓的估值与退出。原表内 CSI800 个别日期有 801 个成员。日期、代码池及来源校验值在 `universes/` |

Qlib 数据包覆盖日历至 2026-11-13。给更晚的课程信号日评分时，把更新后的 `day.txt` 及对应历史成分文件放进同一目录并传 `--qlib-dir`。行情源 SHA-256 与 Qlib 版本记录在准备阶段生成的 `artifacts/panel.json`。

## 组合如何交易

FactorGCL 论文每天建立 TopK 新批次，每批持有一个预测周期。原论文投资模拟使用 10 日和 Top 30。本实验沿用分批规则，并分别检验四个预测周期。[FactorGCL 论文投资模拟小节](https://arxiv.org/html/2502.05218v1)

以 5 日策略为例，初始资金平分为 5 份。每天将到期的那一份滚入当日新批次，每批按信号日分数取 Top 30，目标等权。未到期的另外四批继续持有。各批次使用各自实际可用的资金滚动，市值可以自然漂移。同一证券可以被多批持有。1、10、20 日策略同理，各自独立记账；比较表的每一行是一份独立的初始资金。

- 信号在 `t` 收盘后生成，`t+1` 收盘尝试成交，计划于 `t+1+h` 收盘退出。同一批次换期时，同名持仓按净买卖额执行。买入和卖出各收取实际成交额的 0.05%。不同子账户的逾期卖出独立记账。
- 收盘无有效成交量时不成交，收盘在涨停价时不买，收盘在跌停价时不卖。未买入的份额留现金。到期卖不出的持仓继续估值并逐日重试。持仓缺报价时沿用最近收盘，期末仍未退出的金额另行披露。
- 使用前复权收盘价计算相对市值，支持分数份额，现金收益为零。费用只计上述单边费率。未另加整手取整、最低佣金、额外税费、冲击成本与滑点。平台盘中实际成交由课程执行层决定。
- 第一测试信号从现金开始。仅在测试区间内允许计划到期的批次开仓，期末逐步退出，计入退出费用。净值逐日记录。AR 为按 252 日几何年化的净收益，CR 为累计净收益，SR 为零无风险利率下基于日净收益样本标准差的年化夏普，MDD 为正数表示的最大回撤。
- `outputs/backtest/` 中的 `comparison.csv` 是各模型在本股池的结果，`common_csi300.csv` 是三个模型在相同 CSI300 候选上的结果。每个股池的 `nav_h.csv` 包含现金、费用、换手、滞留市值，`cohorts_h.csv` 记录每一批的信号日、入场日、计划到期日和完整名单。

## 在 CUFEL-Q 中调用

在本目录用项目根目录现有的研究环境运行下面的示例。它用课程账号读真实行情，输出 11 月 12 日收盘计划开仓的新批次。课程环境只需 SDK、Remote、NumPy、pandas，模型参数和训练裁剪上下界打包在 `models/*.npz` 中。

```powershell
..\..\.venv\Scripts\python.exe score_cufel.py --entry-date 2026-11-12 --budget 0.40
```

做对照实验时，可用 `--trained-on`、`--pool`、`--horizon` 显式指定训练池、选股池和持有期。组内主 Agent 可以在 `prepare_daily(context)` 里直接调用这个接口。示例中的 40% 是上层 Agent 分给 GRU 的资金预算。在初始等分时，新建 5 日批次的预算是总资金的 8%。滚动阶段若已有独立批次账本，可通过 `rollover_weight` 传入到期批次的实际可用权重。输入日线与复权因子按交易日、股票一一匹配，价格乘以相对因子，成交量按其倒数换算到信号日口径。

```python
from strategies.cross_sectional_gru.cufel_strategy import plan_daily_cohort

cohort = plan_daily_cohort(context, strategy_budget=0.40)
```

`cohort` 给出 `signal_date`、`entry_date`、`scheduled_exit`、有效候选数量、30 只股票和本批权重。总 Agent 需合并未到期批次、受限持仓、其他策略和现金，再向执行层提交完整的目标组合。日期或数据覆盖不足时接口抛出异常，调用方可保留上一期计划。课程目前的参考盘中标的数量及最后决策时刻（14:55）限制了线上对次日收盘 Top 30 回测的精确复现。

## 复现实验

研究与训练解释器使用 Python 3.11+、NumPy、pandas、PyArrow、PyTorch 和 Matplotlib。原输入文件通过命令行指定。以下命令从本目录执行。

```powershell
python prepare.py "data/csi-daily/RQ_d_prc_volume.parquet"
python bundle.py
```

`bundle.py` 将训练相关代码和 SHA-256 清单打包到 `artifacts/source.tgz`。将该包和 `artifacts/panel.npz` 上传到新实验目录，在服务器上解开代码包，然后用实验 Python 运行：

```bash
python -u run_queue.py /absolute/path/to/panel.npz
```

队列负责核对输入、CPU/CUDA 烟测、三个股池的串行训练，以及最佳权重的纯 FP32 测试集评分。支持从 `last.pt` 的模型、Adam 状态、早停计数和轮次恢复。每轮按固定的 seed 与轮次确定日期顺序。取回 `outputs/models/` 后可以复算：

```powershell
python -m unittest -v test_strategy
python verify_scores.py
python backtest.py
python common_pool.py
python limit_buy_sensitivity.py
python validation_metrics.py
python figures/gen_fig_selected_nav.py
```

`limit_buy_sensitivity.py` 生成选定策略两种涨停成交假设的逐日净值。`validation_metrics.py` 从保存的模型权重复算验证期的 5 日指标。各结果表的 ICIR 和 RankICIR 均采用日度截面相关系数的均值除以总体标准差，未年化。最后一条命令可离线重画正式策略与沪深 300 价格指数的净值曲线，策略取 `selected_nav.csv` 的 `block` 列，指数取 `csi300_close.csv` 的收盘点位，两者在回测首日归一为 1。[净值曲线](results/strategy_vs_csi300_2024_2025.png) · [策略逐日净值](results/selected_nav.csv) · 沪深 300 收盘点位

`inference.npz` 可复制为 `models/股票池名.npz` 供课程环境调用。完整预测、较大的行情与中间缓存保存在 Git 忽略目录内。上游代码的许可与署名保存在 `upstream/LICENSE` 和 `upstream/NOTICE`。

如需复算每日全组合调仓与 5 日分批持有的对照，运行 `python rebalance_comparison.py`，再用 `python figures/gen_fig_selected_nav.py --compare-rebalancing` 绘图。两者共用全 A 模型的 5 日分数，市场参照为沪深 300 价格指数。[对照结果](results/rebalance_comparison.csv)

### 2026 年分钟数据的日频回测

在本目录使用项目的 FinAgent Python 环境（包含课程 SDK 和 PyArrow），将 `--qlib` 指向覆盖至 2026-11-12 的本地 Qlib 中国行情目录，内含 `calendars/day.txt`、`features/股票代码/factor.day.bin` 和指数收盘文件。项目内 `data/minute/2025-01-01_2026-11-12` 提供原始量价，课程接口只用于补充涨跌停价及可选的缺口对照。首次运行会在 `artifacts/minute_oos_2026/` 缓存聚合日线与补充数据。

```powershell
$qlibData = '/path/to/cn_data'
../../FinAgent/.venv/Scripts/python.exe minute_oos.py --qlib $qlibData
../../FinAgent/.venv/Scripts/python.exe minute_oos.py --qlib $qlibData --check-daily-gaps
```

第一条回测命令生成正式策略的指标、净值图与每日批次，第二条额外计算补齐 27 个股票日后的敏感性结果。[2026 年回测结果](回测结果.md)

### 2024–2026 年季度滚动重训

每季开始前，取最近 5 个日历年的沪深全 A 数据。前 4 年半用于初训，最后 6 个月用于选轮数。训练与验证的最后 21 个交易日分别留给最长的收益标签兑现。沿用原 GRU 的四期限等权验证 IC，最多 100 轮、连续 20 轮未提升则早停。确定轮数后，重新初始化模型与 Adam，在整个 5 年窗口内所有已兑现样本上拟合该轮数。两个阶段都用各自训练样本估计裁剪上下界。新权重从下一季首个信号日起生效，之前各批的资金和计划退出日期继续有效。

准备阶段在本机执行，使用上节的 Python 环境和 Qlib 路径。先用 `minute_oos.py --prepare limits` 缓存课程涨跌停数据，再运行 `quarterly_panel.py $qlibData`。它把 2026 年全 A 分钟线聚合为日线，按股票在历史价格与 Qlib 复权收盘最后共同可用日衔接价格尺度。2026 年选股另用项目分钟线自身的 60 日窗口预热。组合覆盖 2024 年初至本地分钟库末日，各季度及年度之间连续记账。

在 Linux GPU 服务器运行 `quarterly_train.py`，参数依次为行情面板、模型输出目录和季度列表。2024Q1 至 2026Q1 使用原 `artifacts/panel.npz`，2026Q2 至 2026Q4 使用扩展的 `artifacts/quarterly/full.npz`。每季输出 `weights.npz`、`selection.json`（逐轮验证轨迹）与 `complete.json`（训练日期和校验值）。将这三份文件按季度放入 `models/quarterly/季度/` 后，在本机运行 `quarterly_backtest.py`。回测会核对每季权重、窗口边界与选轮记录，同步重放冻结权重账户，并按相同交易日对齐沪深 300 价格指数。

### 2024–2026 年年度滚动重训

| 测试年 | 训练年 | 验证年 |
|---|---|---|
| 2024 | 2018–2022 | 2023 |
| 2025 | 2019–2023 | 2024 |
| 2026（截至 11 月 12 日） | 2020–2024 | 2025 |

每年从头训练一次，每轮在上一自然年算四个预测期限的平均 IC，直接使用验证 IC 最高一轮的权重。裁剪参数仅用该年对应的五个训练年估计。训练与验证各预留最后 21 个交易日兑现收益标签。信号日决定模型版本，跨年持仓在原计划日期到期。

在 Linux GPU 服务器运行 `python annual_train.py artifacts/panel.npz artifacts/quarterly/full.npz runs`。训练器为三年分别生成时间配置并调用同一份原始 GRU 训练程序。将 `runs/fits/` 下的三个年份目录复制到本地 `models/annual/`，在本机运行 `annual_backtest.py`。该脚本使用前一节生成的行情面板、市场基准和已校验的对照组合，在 `results/annual_*` 下输出连续净值、分期指标、逐日 IC、每批名单与权重记录。

### 复现 Top30/Drop5 整手对照实验

在本目录使用已安装课程 SDK、NumPy、pandas 和 Matplotlib 的 Python 环境运行下列命令，最后一个参数指向本机的 Qlib 日频库。回放读取年度权重、已有行情面板和同费率五日分批的历史对照，校验逐日预测相关系数、分批账户和 Drop5 成交账本，将结果写入 `results/top30_drop5/`。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python top30_drop5.py "/path/to/cn_data"
```

