# 来源与许可

MAESTRO 是 CUFEL Q-Star 课程小组的研究项目。各目录保留适用的上游署名与许可。引用论文和依赖列表便于追溯研究方法，课程 SDK 和研究数据需分别取得访问权限。

| 模块 | 来源 |
|---|---|
| MASTER | Li 等的 [MASTER](https://ojs.aaai.org/index.php/AAAI/article/view/27767)，保留 [MIT 许可](strategies/cross_sectional_master/LICENSE)。团队补充了重训练、特征工程和信号适配。 |
| OF1 | 团队的相对胜率模型，结合因子模型、条件分布和多种子排名。[实现说明](strategies/cross_sectional_of1/README.md) |
| 红利增强 | 小组成员依据聚宽作者 wywy1995 的文章《红利可以抄底吗》（编号 61657）实现本地选股及回测，并适配课程数据和账户。 |
| GRU 与 FactorGCL | [GRU 独立复现](https://github.com/adrianelo0107/GRU-Replication) · [许可](strategies/cross_sectional_gru/upstream/LICENSE) · [署名](strategies/cross_sectional_gru/upstream/NOTICE) · [FactorGCL 独立复现](https://github.com/adrianelo0107/FactorGCL-Replication) · [许可](strategies/cross_sectional_factorgcl/upstream/LICENSE) · [署名](strategies/cross_sectional_factorgcl/upstream/NOTICE) |
| FactorVAE | Duan 等，[AAAI 2022](https://ojs.aaai.org/index.php/AAAI/article/view/20369)。公开版用三层 PyTorch 适配模块满足项目复现代码的接口及参数命名。 |
| TRIALS | Han 等，[Select and Trade](https://arxiv.org/abs/2301.10724) 与[作者实现](https://github.com/The-FinAI/trials)。本项目使用 PyTorch 实现配对实验。 |
| FinAgent | [DVampire/FinAgent](https://github.com/DVampire/FinAgent) 的 A 股研究适配，保留[原始版本信息](FinAgent/UPSTREAM.json)及 [MIT 许可](FinAgent/LICENSE)。 |

路演图解取自小组课程汇报，保留课程和学校标识以说明项目背景。校名及标识归相关机构所有。
