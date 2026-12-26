# 运行与依赖

## 无需课程账号的两项演示

在根目录使用 Python 3.11 或更高版本。下面的命令只依赖标准库。

```bash
python demo.py
python demo.py --return20 -0.04 --volatility 0.25 --cautious --loss 0.04
python docs/verify_results.py
```

`demo.py` 直接导入 Agent 使用的市场规则、整手计算及成交归属代码。参数为小数，`--loss 0.04` 表示盘中权益较开盘下降 4%。`--cautious` 模拟一次谨慎建议。成交假设为全部执行。可以把 `--return20` 改为 0.03，观察规则上限升至 98%。

`docs/verify_results.py` 读取公开的归一化净值，输出累计与年化收益、夏普、回撤、相关性及同跌日统计。完整交易回放需要单独准备下述输入。

## 课程环境中的 Agent

在 Python 3.12 虚拟环境中安装课程提供的 `arena-sdk 0.2.7`，需要取数时再安装课程的研究数据接入组件。以下命令在根目录执行。组合测试会生成临时日历、行情和模型分数，模型响应由测试夹具提供。

```bash
python -m pip install numpy pandas pyarrow python-dotenv
python -m unittest discover -s research/multi_strategy -p "test*.py"
arena selfcheck submission
arena daycheck submission --seed 42 --out out/daycheck
```

缺少有效当日信号时，执行入口会选择 HOLD。需要生成策略信号时按[组合研究说明](../research/multi_strategy/README.md)准备数据并选择运行方式。

| 模式 | 盘前输入与决策 |
|---|---|
| `fixed` | 固定策略预算 |
| `rules` | 以沪深 300 近 20 日收益和年化波动率约束总仓 |
| `llm` | 结合昨日实绩、策略重叠、仓位等信息微调预算，可在第二轮核查新闻标题 |
| `unified` | 读取研究端生成的账户级目标，直接核验日期、持仓和交易限制 |

三策略模式由 `research/multi_strategy/signals.py --team` 生成候选，指定日期、输出文件和已有预测归档。盘前输入直接交给课程 Daily Exchange。平台端由 `context.llm` 提供模型访问，本地回放的 `live_llm.py` 从本机环境文件读取兼容服务的配置。两次模型调用分别负责预算和个股，模型缺席或返回无效时走代码中的回退规则。

## 历史研究输入

- 课程账号、证书与服务地址按课程开发包装到本机。将个人配置放在本机 `.env`，行情、财报、标题、历史成份和企业行动记录按各研究脚本的目录约定存放。
- Qlib 日线目录可通过 `QLIB_CN_DATA` 指定。跨股票池的 OF1 原始实验目录由 `MAESTRO_RESEARCH_ROOT` 指定。原研究依赖的冻结训练权重、特征面板、个股级预测、第三方数据快照需自行配置。
- [各策略目录](../strategies)记录不同模型的依赖、标签、训练窗口和推理方式。训练环境各自独立。文档中 `out/`、`models/`、`artifacts/`、`data/` 等路径均指研究环境中的本地输入或产物。仓库仅附选定汇总记录和公开展示图。
- [FinAgent](../FinAgent) 是独立实验。进入该目录，按其说明设置单独的虚拟环境和模型服务参数。
