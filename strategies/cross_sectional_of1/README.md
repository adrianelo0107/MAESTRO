# OF1 模型迁移

这里使用完整 OF1 的 `late/shared` 权重。迁移所需的原代码副本在 `upstream/`。运行需要原 FactorVAE 与 OF1 的锁定资产及 Qlib 历史数据。

`artifacts/frozen.tgz` 是本地模型归档约定路径，包含五个种子的 OF1、FactorVAE 教师、重排头、岭回归初值及原市场状态先验。复刻校验仍会读取原实验的历史特征和预测归档。

1. 在 CUFEL 根目录运行 `python strategies/cross_sectional_of1/aggregate.py --output out/of1/daily.parquet`，从已有的课程分钟归档聚合日线。本机需安装 DuckDB、pandas 和 PyArrow。
2. 将日线及本目录的代码拷贝到 GPU 服务器的独立工作目录。用已有 PyTorch、Qlib 和 PyArrow 环境运行 `python provider.py ~/quant_shared/data/qlib/cn_data qlib daily.parquet`。Qlib 生成目录须尚未存在。
3. 在该目录运行 `bash run_inference.sh`。脚本按完成标记恢复中断的步骤。默认使用原实验所在的 `~/FactorVAE_rank_period_2025` 和 `~/FactorVAE_session_factor_20261126`，可用 `CUFEL_OF1_PYTHON` 指定 Python。
4. 保持 `cross_sectional_factorvae/execution.py` 与 OF1 代码目录为同级目录结构。运行 `python backtest.py qlib <full.npz> <panel_audit.json>`，传入 CUFEL 的整手交易行情面板及审计。
5. 把服务器的 `results/` 下载回本目录。在项目内运行 `python strategies/cross_sectional_of1/report.py` 汇总净值、指标和报告。

输入价格字段使用复权价格，成交量和成交额按训练行情换算为复权手数和千元。实际可交易性使用 CUFEL 行情面板的停牌与方向性涨跌停信息，并通过复权因子将份额换算为真实股数。预测分数使用当日收盘后可取得的信息，交由下一交易日收盘撮合。
