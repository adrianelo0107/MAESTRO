# FinAgent 的 CUFEL A 股研究适配

此目录包含 A 股适配用到的上游模块、提示模板和本地研究入口。来源和 commit 保存在 `UPSTREAM.json`，MIT 许可保存在 `LICENSE`。完整的上游下载器和海外市场示例见[作者仓库](https://github.com/DVampire/FinAgent) · [论文](https://arxiv.org/html/2402.18485v3)

适配复用作者 `tools/main.py` 的五阶段流程、HTML/XML 提示模板、技术策略、FAISS 记忆与检索。模型 API 由使用者填写，离线 smoke 使用固定测试响应。

## 当前实验

| 股票代码 | 公司 | 选股覆盖方向 |
|---|---|---|
| 000001 | 平安银行 | 银行 |
| 600000 | 浦发银行 | 银行 |
| 600519 | 贵州茅台 | 白酒 |
| 000333 | 美的集团 | 家电 |
| 300750 | 宁德时代 | 动力电池 |
| 002594 | 比亚迪 | 汽车 |
| 600030 | 中信证券 | 证券 |
| 600276 | 恒瑞医药 | 医药 |
| 601318 | 中国平安 | 保险 |
| 601899 | 紫金矿业 | 有色金属 |

配置位于 `configs/cufel_a_shares.json`。行情历史从 2026-07-01 开始，技术工具的历史成绩使用 2026-09-01 至 2026-09-30，模型回测使用 2026-10-08 至 2026-11-11。首笔交易的信号日为 2026-09-30。上半年课程日线和复权因子抽查返回 `DATA_NOT_AVAILABLE`，按当前约定先使用下半年数据。

每只股票独立使用 100 万元账户，BUY 使用可用现金购买尽可能多的整手，SELL 卖出全部可卖持仓，HOLD 持有。每只股票均提供相同成交时序与费用的买入持有基准。十只股票的结果逐行汇总到 `summary.csv`。

## 环境

请将课程授权安装包放入仓库根目录的本地 `wheels/` 目录。在本目录的 PowerShell 中执行以下命令，使用 Python 3.12。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install ..\wheels\arena_sdk-0.2.7-py3-none-any.whl ..\wheels\arena_remote_experimental-0.0.1-py3-none-any.whl
.\.venv\Scripts\python.exe -m pip install -r requirements-cufel.txt
.\.venv\Scripts\python.exe -m pip check
```

此入口使用 `requirements-cufel.txt`，图表由 matplotlib 和 mplfinance 直接生成。

课程连接读取上一级已有 `.env` 和其中配置的 CA 文件。各组员在本机配置课程凭据。模型配置使用本目录 `.env`。这两个配置文件、研究数据、虚拟环境、运行结果均已加入 Git 忽略规则。

## 填写模型 API

复制空白模板，填写本机模型配置。

```powershell
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

用编辑器填写以下四项。

| 字段 | 内容 |
|---|---|
| `FINAGENT_LLM_BASE_URL` | 服务商提供的 OpenAI 兼容 API 根地址，通常包含 `/v1` |
| `FINAGENT_LLM_API_KEY` | 自己的聊天服务密钥 |
| `FINAGENT_LLM_MODEL` | 聊天模型名称 |
| `FINAGENT_EMBEDDING_MODEL` | 文本嵌入模型名称，用于原版 FAISS 记忆检索 |

默认启用视觉输入，聊天模型应支持图像。可通过 `FINAGENT_VISION_MODEL` 为低层与高层反思指定同一聊天服务上的视觉模型。嵌入服务可通过 `FINAGENT_EMBEDDING_BASE_URL` 和 `FINAGENT_EMBEDDING_API_KEY` 单独配置，留空时沿用聊天服务地址和密钥。

如果使用纯文本模型，将 JSON 中 `vision_enabled` 改为 `false`。这种设置会保留文字和数值分析，图表内容无法参与模型推理。API 服务需要支持提示模板要求的 XML 输出。

`FINAGENT_MAX_OUTPUT_TOKENS` 默认 4096，`FINAGENT_TIMEOUT_SECONDS` 默认 120。修改模型配置后重新启动命令即可。

## 下载与检查数据

```powershell
.\.venv\Scripts\python.exe run.py prepare
.\.venv\Scripts\python.exe run.py check
```

`prepare` 保存完整快照并校验文件哈希。已有匹配快照会直接复用。仅延长结束日期时，先校验已有数据再增量补充。修改股票或其他取数条件时重新获取完整数据。`prepare --force` 可强制刷新所有数据。`check` 显示数据覆盖和待填写的模型字段。

行情、复权因子、涨跌停与新闻均来自课程接口。新闻通过公司名称及别名关联。2026-09-30 新闻资源不可用，部分日期正文读取受限，改为使用真实标题，缺口写入快照 manifest 并告知模型。详细样本数量和覆盖说明见 `data.md`。

## 验证与回测

先运行离线流程验证，默认每只股票 3 个交易日。

```powershell
.\.venv\Scripts\python.exe run.py smoke
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`smoke` 使用真实课程数据、固定 XML 响应和测试嵌入向量，验证图表、五阶段提示、记忆、成交和结果落盘。其收益数值仅用于检查计算与文件输出。

填好模型 API 后，可先运行一只股票 3 日。

```powershell
.\.venv\Scripts\python.exe run.py run --symbols 000001 --max-days 3
```

完整运行当前 10 只股票和配置区间。

```powershell
.\.venv\Scripts\python.exe run.py run
```

每只股票每天通常调用 5 次聊天或视觉模型，并进行多次嵌入调用。当前 25 个评估交易日、10 只股票约需 1250 次聊天或视觉调用，服务商重试可能增加实际请求数。

已验证的 API 响应保存在 `outputs/api_cache.sqlite`。中途失败后重新执行相同命令，会创建新结果目录并复用相同请求的缓存。结果目录中的 `run.json` 记录 COMPLETE、FAILED 或 INTERRUPTED 状态。自定义 `--output` 应指定空目录。

## 查看结果

每次运行生成 `outputs/llm_backtest_日期时间_编号/` 或 `outputs/smoke_日期时间_编号/`。

| 文件 | 内容 |
|---|---|
| `run.json` | 参数、数据 fingerprint、上游版本、运行状态与调用统计 |
| `summary.csv` | 各股票总收益、年化、Sharpe、回撤、费用和基准比较 |
| `股票代码/decisions.csv` | 信号日、执行日、请求动作、实际动作、成交量、费用、阻断原因及决策理由 |
| `股票代码/equity.csv` | 每日资产、现金、持仓及收益 |
| `股票代码/buy_hold_equity.csv` | 买入持有基准 |
| `股票代码/equity.png` | 净值对比图 |
| `股票代码/json/`、`html/` | 五阶段逐日输入、输出和提示模板 |
| `股票代码/memory/` | 三类记忆及 FAISS 索引 |
| `股票代码/plots/` | 信号日前的 K 线与既往交易图 |
| `股票代码/pipeline.log` | 原始流程的详细日志 |

## 实验口径

- 使用信号日结束时的信息，下一交易日原始开盘价成交，执行日原始收盘价估值。历史图表与技术指标仅使用截至信号日的复权因子。
- 使用 100 股整手、T+1、开盘涨跌停和成交量检查。费用默认佣金万分之 2.5、最低 5 元、卖出印花税万分之 5、过户费十万分之 1，均可在配置中修改。
- 当前执行模拟采用理想开盘成交和费用，分红、送转到账与滑点尚未纳入。收益含交易费用，现金账户未计利息。
- 冷启动记忆逐日积累。技术工具历史成绩仅使用评估期之前的数据。预训练模型可能已见过历史回测信息，模型知识带来的泄漏仍需在分析中考虑。
- 论文还使用额外情绪、专家观点等数据。本次接入课程行情、公司新闻和技术策略。指标采用常见年化定义，与作者原 `metrics.py` 的部分口径存在差异，见 `code.md`。
- 本目录提供本地研究回测。课程提交需要按开发包的三方法接口封装，相关接口要求以项目根目录开发指南为准。

实现说明见 `code.md`，论文与适配方案见 `summary.md`，审查与验证记录见 `code_review.md`。
