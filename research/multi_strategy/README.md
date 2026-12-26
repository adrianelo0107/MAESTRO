# CUFEL 多策略 Agent

路演中的三策略预算模式通过 `--team` 启用。下列历史回放命令需要本地信号、行情和账户文件，详见[运行与依赖](../../docs/setup.md)。

另一项研究中的统一 Top30/Drop5 组合使用 OF1 和红利增强。两路提名合并、去重后，在同一账户选股和配权。盘前计划由确定性优化程序生成，14:50 由 CUFEL Agent 提交。[双策略实验与运行命令](双策略组合优化.md) · [平台入口](../../submission/agent.py) · [持仓及风险计算](../../submission/portfolio_book.py)

## 早期三策略联调与 MASTER 单测

`--team` 启用 OF1、红利和 MASTER。MASTER 将五个种子的沪深 300 截面百分位排名取平均，按分数降序、相同分数按带交易所前缀的代码升序取前 30。归档末个信号日为 2026-11-11，可用于 11 月 12 日。模型预测收盘价 `close[D+5] / close[D+1] - 1`，本次接入采用组员的每日等权 Top 30 接口。名义预算乘以各策略的目标，按证券代码合并，执行账户风控和整手规则后统一下单。个股复核覆盖 MASTER 的候选及旧持仓，日末按成交股数计算各自扣费后损益。[模型和特征说明](../../strategies/cross_sectional_master/README.md)

从项目根目录执行。首日可省略业绩归因。次日信号传入上一交易日的 `performance.json`。MASTER 单测用 `fixed` 把全部名义预算给 MASTER，账户总股票目标上限为 98%。

```powershell
$py = ".\FinAgent\.venv\Scripts\python.exe"
& $py research/multi_strategy/signals.py 2026-11-02 out/message.md --team
& $py research/multi_strategy/replay.py --team --start 2026-11-02 --end 2026-11-05 --mode llm --out out/multi_strategy/my_team
& $py research/multi_strategy/signals.py 2026-11-03 out/message.md --team --previous-performance out/multi_strategy/my_team/2026-11-02/performance.json
& $py research/multi_strategy/replay.py --master-only --start 2026-01-05 --end 2026-11-12 --mode fixed --out out/multi_strategy/my_master
```

生成新信号时，在研究端用带 PyTorch 的 Python 运行组员的 `infer.py`，传入截至信号日的完整截面特征 NPZ。再用 `--master-signals` 将生成的分数送入相同的单策略或团队入口，日期按上一交易日精确匹配。例如使用自备特征批次验证：

```powershell
$master = "strategies/cross_sectional_master"
python "$master/infer.py" "$master/examples/batch_2026-11-11.npz" --output out/master_scores.csv
& $py research/multi_strategy/signals.py 2026-11-12 out/message.md --master-only --master-signals out/master_scores.csv
```

团队联调的 `portfolio.csv` 按股票列出 `of1_shares`、`dividend_shares`、`master_shares` 和账户总股数 `shares`。`fills.csv` 记录每只股票实际的净成交。例如 11 月 2 日 `300394` 合计买入 100 股，归属 OF1 的有 36 股，MASTER 有 64 股。对应四日联调文件在 `out/multi_strategy/of1_dividend_master/live/`，独立回测在 `out/multi_strategy/master_standalone/2026_fixed/`。

## OF1 与红利增强联调

OF1 五个种子共享一个策略预算，红利增强在月初选择低波及价值股票。交易日 D 开盘前，Agent 先比较 D−1 收盘已经确认的两种策略实绩，再复核 D−1 全天的公司新闻和公告类标题。两步都在 `prepare_daily` 完成。14:50 盘中执行只使用已经确定的预算、个股决定及当时的交易条件。本地研究端使用自己的模型配置，提交端调用课程的 `context.llm` 端口。

从仓库根目录运行以下命令。日期区间从月首开始，用现金账户同时检验首次建仓和后续延续。相同输入下再次真实调用，模型可能给出不同决定。

```powershell
$py = ".\FinAgent\.venv\Scripts\python.exe"
& $py strategies/dividend_enhancement/fetch_inputs.py 2026-11-02 2026-11-05
& $py strategies/dividend_enhancement/signals.py 2026-11-02 2026-11-05
& $py research/multi_strategy/fetch_news.py 2026-11-02 2026-11-05
$pair = @("--start","2026-11-02","--end","2026-11-05","--dividend-dir","out/dividend_signals","--without-gru")
& $py research/multi_strategy/replay.py @pair --mode llm --out out/multi_strategy/my_run/live
& $py research/multi_strategy/replay.py @pair --mode fixed --out out/multi_strategy/my_run/fixed
& $py research/multi_strategy/replay.py @pair --mode llm --daycheck --out out/multi_strategy/my_run
& $py research/multi_strategy/signals.py 2026-11-02 out/message.md --mode llm --dividend-dir out/dividend_signals --without-gru
```

固定对照给 OF1 和红利各 50% 名义预算。真实模型每天从等权开始，可在两者间转移 5 个百分点，再选择沿用规则总仓上限或另降 5 个百分点。总仓上限在整合全部股票意向后应用，低于上限的意向不强行加仓。OF1 的预算分到五个种子，红利保留持续入选股的原有数量，额度不足或账户风控触发时可以减仓。月中上调红利预算并不触发补买。模型错误时 Agent 回退到规则，真实回放会将未采用模型的日期标为测试失败。

**第一轮读取实际业绩。** D−1 每个策略的损益由前收盘持仓估值、D−1 收盘持仓估值和当日成交计算，包含未实现盈亏，扣除成交费用。股票在策略间有归属转移时，按同一股票的实际成交均价结算，只有内部转让时用决策参考价。费用按净买入或卖出方向分给实际参与该方向的策略。各策略净损益之和应等于账户收盘权益变化。预算收益率的分母是 D−1 期初账户净值乘以当日该策略名义预算，对账户收益贡献的分母是 D−1 期初账户净值。模型同时看到指数收益、波动、回撤以及换仓日程。缺少可靠归因时，OF1 和红利各半；已有归因也允许维持等权。

**第二轮核对个股事件。** 查询 D−1 全天的 `text.news.eastmoney_articles`。持仓来自上期收盘归因，也可显式提供 `news_holdings`。检索范围包括持仓、OF1 每个种子的前 55 名及其他启用策略当日候选。仅保留能直接关联公司的报道或公告类标题，过滤传闻、否认及主体不清或方向冲突的材料。每只留一条，优先严重负面，最多提交 24 条。模型看到第一轮的预算和个股材料，以证券代码和文档编号作答。无材料、复核失败或模型选择跳过时，沿用原组合。来源是东方财富收录的标题；没有接入巨潮公告全文。周一用上一个交易日，周末和交易日 D 早晨的消息不在窗口内。

**执行。** 剔除会取消新增买入，并尽量卖出现有股份。利好仅提高已有可执行目标，默认相对增加 20%，遵守单股 6%、总仓余量、交易方向和整手限制。增加后不足一手的改动落为零。多策略重叠股在账户组合中处理一次。执行受阻时按实际成交更新各策略归属。次日依据新信号和新材料重新判断。

**每日文件交接。** 收盘端先对齐持仓和成交，在 `closing_attribution_inputs.json` 写入交易日 `day`、期初/期末权益 `opening_equity` 和 `closing_equity`、分策略的 `opening_book` 和 `closing_book`、前收盘/当日收盘/决策参考价 `opening_prices`、`closing_prices`、`decision_prices`，以及逐笔 `trades` 和按策略汇总的当日名义 `budgets`。每笔成交含 `symbol, direction, quantity, price, fee`。次日盘前投递信号，开盘初始化另行投递收盘持仓账本。连续回放已自动完成这两项；平台运行时由小组每日投递。

```powershell
$d = "out/multi_strategy/my_run/live/2026-11-02"
& $py research/multi_strategy/performance.py "$d/closing_attribution_inputs.json" "$d/performance.json"
& $py research/multi_strategy/signals.py 2026-11-03 out/message.md --mode llm --without-gru --dividend-dir out/dividend_signals --previous-performance "$d/performance.json"
```

历史版本同时使用新闻和公告类标题，2026-11-02 至 11-05 的结果保存在 `out/multi_strategy/of1_dividend_news/live`。该次回放每天筛入 6 条材料，四日均给 OF1 和红利各半预算，股票总仓上限依次为 80%、80%、85%、85%。5 个百分点是初版联调的策略预算档位，未经过收益优化。每天从等权重新选择，预算从 45% 切到 55% 时，相邻两天的变动可达 10 个百分点。

| 文件 | 对应问题 |
|---|---|
| `llm_audit.jsonl` | 向哪个模型发了什么摘要，返回的方向、风险和理由是什么 |
| `allocations.csv` | 每天给两个策略各多少预算，收盘各自实际占净值多少，剩多少现金 |
| `targets.csv` | 请求交易时每只股票的总目标股数、目标权重和净买卖量 |
| `fills.csv` | 每笔实际成交的方向、股数、价格和费用 |
| `portfolio.csv` | 每天实际持有的每只股票、账户权重、OF1 与红利各自归属多少股 |
| `stock_events.csv` | 每笔个股决定的证据编号、昨日持股、策略原目标、调整目标与实际收盘股数；没有决定时只有表头 |
| 每日目录内的 `decision_snapshot.json`、`performance.json` | 当日使用的新闻日期、候选材料和复核状态，以及收盘后生成、供下一交易日使用的损益归因 |

2026-11-02 至 11-05 的双阶段联调从 100 万元空仓开始。DeepSeek 完成 4 次预算判断，四天均维持 OF1 和红利各半。四天进入复核的个股材料依次为 6、1、0、0 条，前两日均收到空调整列表。分钟回放模拟成交 252 笔，零拒单，四日收盘逐股及账户损益对账均通过。输出位于 `out/multi_strategy/premarket_events_final/live/`。另一个构造情景覆盖了有动作的路径：同一股票两策略合计持 400 股，确认违约后只有 200 股可卖，实际目标降至 200 股；另一只原目标 500 股，确认重大合同后增至 600 股。该情景使用预设模型回复，断言一直覆盖下单和收盘账本重建。

早期仅输入数值摘要的 2026 年 11 月 2–5 日回放使用 100 万元初始现金，DeepSeek 每日作出一次有效决策。首日 OF1 与红利预算分别为 45% 和 55%，其余三日各 50%。四天共成交 180 笔，零拒单，按股票核对的目标股数全部成交。11 月 5 日收盘有 69 只股票，OF1 归属市值占净值 38.40%，红利为 34.38%，现金为 27.22%。固定各半且总仓上限 98% 的对照期末持有 70 只。首日模型文字称红利适格股更多，当天实际红利候选只有 7 只，OF1 各种子前 50 合集有 65 只。原始运行归档于 `out/multi_strategy/of1_dividend_final/`。

盘前信号可附上 `previous_close_weights`，例如空仓启动时填 `{"of1":0,"dividend":0,"cash":1}`。历史回放用成交账本及前收盘估值生成此项，独立导出信号时可由账户侧追加。上一交易日实际持仓按日传入初始化账本。两个输入通过课程 Daily Exchange 投递。[红利信号和执行口径](../../strategies/dividend_enhancement/README.md)

## 原 GRU 与 OF1 组合及通用执行流程

1. 策略负责人在 D−1 收盘后准备 D 日信号。GRU 提供新批次的 30 个代码，OF1 提供五个种子各自的沪深 300 排名。研究端将有日期的信号写成 JSON 文本，作为课程 Daily Exchange 的 `planning-input/message.md`。文件内仅含当日需要的排名和配置。盘前校验交易日及上一已收盘交易日，整份数据过期、格式错误或缺失时，当天 HOLD。单个策略主动缺席时可省略它的条目，余下策略照常工作。
2. `prepare_daily` 产生不可变的当日 Plan。默认模式 `fixed` 给 GRU 和 OF1 各 50% 名义资金预算。GRU 每天轮动一批，正常新批最多用 GRU 预算的五分之一。OF1 五个种子各占总账户预算的 10%，各自以 Top50/Drop5 选股，保留股票随市值漂移，95% 的可用子预算分给新入选股票。预算表示可用额度，实际股票仓位还取决于取整、信号与成交约束。
3. `initialize_execution` 将上一交易日收盘后的分策略持股台账与平台真实持仓逐股对账。现金账户首次启动可使用空账本。已有持仓却缺账本、日期错误或股数不符时，当天 HOLD。台账以整数股记录归属，同一只股票可以属于多个策略或不同批次。
4. 北京时间 14:50，用最新一批行情合并全部意向，先按总账户净额计算，再按 100 股整手向下取整。固定组总股票仓位上限 98%、单股目标上限 6%。若账户权益较开盘下降超过 3%，本次决策的股票仓位上限进一步收紧到 60%。这三个阈值是框架初值。已锁定的仓位可在客观上超过上限，风控先保留不可卖部分，再缩减可调整仓位。参考价缺失且无法构造完整组合时 HOLD。正常日最多一次调仓申请，14:55 消化反馈。盘中触发检查集中在 14:50。
5. 成交后按真实总股数回分给原持仓与新增批次，逐股核对所有策略合计。拒单时保留原归属。未到期 GRU 批次通常延续；风控可提前缩减，无法卖出的到期余股继续保留原批次标识。两策略买卖相抵、账户股数不变时可以完成内部归属转移。

## 每天怎样调权

| 输入的 mode | 组合行为 |
|---|---|
| `fixed` | GRU 和 OF1 等预算，执行账户风险限制。默认使用这个基线。 |
| `rules` | 盘前读取截至上一交易日的 21 个沪深 300 收盘点，计算 20 日收益及日对数收益年化波动率。20 日收益为负时，波动率超过 22% 将总仓位上限设为 70%，其余负收益情况设为 85%；其他情况为 98%。 |
| `llm` | 先结合上日实绩、指数和容量决定预算，可在策略间转移 5 个百分点并下调总仓上限。随后有合格公司材料时，再调用一次模型复核个股。两层各有独立的回退规则。盘前输入设 `stock_event_review: false` 可仅运行预算分配。 |

## 复现与查看明细

从项目根目录运行。研究端 Python 需要课程 SDK、pandas、NumPy 和 PyArrow。第二个命令在 SDK 的合成盘中行情上跑完 46 个决策点，带入两个真实策略的历史排名。第三个命令使用真实分钟线连续回放，本地只调用会下单及收取反馈的两个批次。

```powershell
.\.venv\Scripts\arena.exe selfcheck submission
.\FinAgent\.venv\Scripts\python.exe research/multi_strategy/replay.py --daycheck
.\FinAgent\.venv\Scripts\python.exe research/multi_strategy/replay.py --start 2026-01-05 --end 2026-11-05 --out out/multi_strategy/2026_fixed
.\FinAgent\.venv\Scripts\python.exe research/multi_strategy/replay.py --start 2026-01-05 --end 2026-11-05 --mode rules --out out/multi_strategy/2026_rules
.\FinAgent\.venv\Scripts\python.exe -m unittest discover -s research/multi_strategy -p test_agent.py
```

历史回放以 100 万元现金启动，1 月 5 日按前一交易日的信号建仓。14:50 冻结数量，假定立即接纳，在 14:51 开始的分钟用开盘价成交（行情结束标签为 14:52）。两策略共用整手、T+1、按方向涨跌停以及先卖后买的现金约束。买卖佣金各为 0.025%，卖出另收 0.05% 印花税。执行分钟缺有效成交或触及方向限制可导致整单拒绝。收盘按当日最近可用原始报价估值，缺当日报价沿用前值，采用课程账户的公司行为口径。没有模拟排队和市场冲击。

| 2026-01-05 至 2026-11-05，共 202 个交易日 | 累计收益 | 最大回撤 | 夏普 | 日均股票仓位 | 累计费用 |
|---|---:|---:|---:|---:|---:|
| 固定预算 | +1.42% | 9.22% | 0.219 | 67.83% | 15,555.67 元 |
| 规则调总仓位 | +0.84% | 8.62% | 0.154 | 66.04% | 17,534.11 元 |
| 沪深 300 价格指数 | −11.16% | 21.23% | −0.695 | — | — |

固定组有 188 天调仓成交，13 天因持仓或拟买股票缺有效参考价而 HOLD，1 天因执行时交易约束变化被整单拒绝。共 7,912 笔逐股成交。两个账户各 202 次收盘对账均通过。固定组中，GRU 与 OF1 单日最多共同持有 27 只股票。规则组通过改变股票仓位降低了这段历史的最大回撤，也降低了累计收益。这组 202 天结果来自固定预算与规则预算。OF1 与红利的真实模型联调另见上节。

每次回放在 `--out` 下写入 `daily.csv`、`fills.csv` 和 `summary.csv`。每个日期目录还有盘前信号、初始化账本、14:50 决策快照、收盘股数和次日账本，便于定位某笔买卖。11 月 5 日是现有 GRU 入场批次清单的最后一天，之后的成交日期需要补充新信号。

## 组员怎样接进来

对于能每天提供**完整多头组合**的策略，在 `submission/portfolio_rules.py` 的 `TEAM_BUDGETS` 注册策略 ID 和账户预算，例如 `{"trend": 0.20}`。这会给新策略预留 20%，其余 80% 由 GRU 和 OF1 分配。在每日信号文件增加 `"targets": {"trend": {"600000": 0.25, "000001": 0.15}}`。两个权重是该策略自己预算的比例，对整个账户分别贡献 5% 和 3%，其余保留现金。按目标减仓时也受整个账户的可卖量和整手约束。

- **显式空目标** `"trend": {}` 表示请求退出该策略；若当天该策略没出信号，省略整个 `trend` 键即可延续已有头寸。GRU 缺新排名时会继续处理已有批次的到期，缺席的 OF1 种子延续已有股票。整份信号文件失效时，账户进入 HOLD。
- **带批次、到期、换出数或其他状态的策略**，在 `portfolio_book.propose` 增加对应的持仓更新规则，并用跨日测试覆盖买入、延续、退出和拒单。组员只需说明信号可用时点、权重分母和退出规则，合并下单与成交归属沿用同一套代码。

## 从历史测试接到新的交易日

研究端用下列命令生成一份可检查的每日信号文件。第一行使用归档；第二行允许传入同一信号日生成的 GRU `CohortPlan` JSON 和五份 OF1 `signals_<seed>.parquet` 所在目录。既有年度 GRU、OF1 的原权重和研究实现继续使用，部署机上的新日推理及文件投递属于独立的数据供应环节。

```powershell
python research/multi_strategy/signals.py 2026-10-12 out/message.md
python research/multi_strategy/signals.py <交易日> out/message.md --gru-plan <当日GRU计划.json> --of1-results <OF1分数目录>
```

每日信号由课程 Daily Exchange 的盘前 MD 入口投递；跨日台账通过初始化 JSON 入口投递。SDK 的 `ExecutionState` 只在当天传递。研究回放已实现外部重建账本：用当时的计划、14:50 权威持仓、报价、方向许可，以及最终成交状态和收盘实际股数，独立重建次日账本，并与 Agent 内部归属逐日核对。示例可直接使用回放输出。

```powershell
$d = "out/multi_strategy/2026_fixed/2026-01-05"
python research/multi_strategy/close_book.py "$d/decision_snapshot.json" "$d/closing_shares.json" executed 2026-01-06 out/parameters.json
```

正式运行前仍需落实新信号生成、账户与成交快照获取、冻结文件投递三个环节。当前课程包的示例盘中标的范围有限；缺少拟交易股票有效参考价时，框架会按风险规则保留持仓。SDK 本地 46 轮联调使用所选信号股票的合成行情，不能据此推断线上覆盖范围。课程每日文件交换 · [本地信号导出](signals.py) · [分钟回放](replay.py) · [跨日台账重建](close_book.py)
