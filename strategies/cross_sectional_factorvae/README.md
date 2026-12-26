# CUFEL-Q FactorVAE 日频截面选股

FactorVAE 用沪深全 A 的 20 个 Alpha158 特征预测次日收盘后的 1 日收益。每天对全部可用股票共同估计先验因子，再在当日沪深 300 成分股内使用 Qlib TopkDropout，目标持有 50 只、每日计划换出至多 5 只。在下一交易日的收盘价执行。[课程费率对照回测](课程费率对照回测.md)

训练、验证和测试按年度 GRU 的自然年窗口滚动。每年独立训练种子 42–46，使用验证年日均 RankIC 最高的权重。`upstream/code/` 包含复现程序和公开版用于兼容权重参数名的 PyTorch 层。迁移保留特征、模型、训练算法及早停设置。实验采用 2026-11-15 的 Qlib 中国日线快照和 CUFEL 的方向性成交约束，截止 2026-11-12。

## 复现

在具有 PyTorch 及 Qlib 0.9.7 的 Linux 环境下执行。`--panel` 和 `--audit` 使用同一项目 GRU 回测的完整行情面板及审计记录。

```bash
python prepare_annual.py --provider /path/to/cn_data
python parallel_train.py 2024 2025 2026 --workers 5
python backtest.py --provider /path/to/cn_data --panel ../cross_sectional_gru/artifacts/quarterly/full.npz --audit ../cross_sectional_gru/artifacts/quarterly/panel_audit.json
python backtest.py --provider /path/to/cn_data --panel ../cross_sectional_gru/artifacts/quarterly/full.npz --audit ../cross_sectional_gru/artifacts/quarterly/panel_audit.json --whole-lots --output results/lot_runs
```

把服务器生成的 `results/seed_runs/` 和 `results/lot_runs/` 复制到同名本地目录。使用 CUFEL 的研究 Python 环境从本目录运行 `replay_gru.py --qlib /path/to/cn_data` 和 `compare.py`。后者生成独立的课程费率回测报告、分口径的逐日净值和逐种子指标。整手回放按 100 万元初始资金、原始股数及 100 股订单单位记账，按复权市值差额结算公司行动。

在服务器上可用 `score_session.py 2026-11-11 --year 2026 --seed 42 --output signal.csv` 从已准备的面板和权重生成信号。输出包含先验预测均值、预测标准差和当日沪深 300 成分标记。模型使用完整市场截面构造先验，回测入口按成分标记筛选后将预测均值交给 Qlib 交易策略。

## 原版长度重训

使用 2015-11-13 至 2023-11-12 的八年区间训练，2023-11-13 至 2024-11-12 验证。种子 42–46 各拟合一次，选中的权重覆盖 2024-11-13 至 2026-11-12。[原版长度回测报告](FactorVAE原版长度回测.md)

```bash
python train_long_window.py --prepare --provider /path/to/cn_data
python train_long_window.py --workers 5
```

回放时，在常规回测命令上加 `--start 2024-11-13 --years 2024 --score-panel artifacts/long_window/panel --runs artifacts/long_window/runs`。上一版年度权重的回放用常规面板、年度权重目录和三个年份，只加相同的测试起始日。两套方案分别执行连续与整手回放。`compare_long_window.py` 读取核验后的日度账本和预测统计并生成独立报告。

用同一组固定权重回测沪深全 A 时，先运行 `prepare_all_a_execution.py` 补取课程涨跌停数据，再给回测入口传入 `--pool all_a --execution-flags artifacts/all_a/execution_flags.npz --audit artifacts/all_a/execution_audit.json`。沪深 300 对照使用相同成交数据。[全 A 选股回测报告](FactorVAE全A选股回测.md)
