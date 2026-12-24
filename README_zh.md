# DuetMem

**面向长期对话智能体的外显记忆与内隐记忆**

[![Tests](https://github.com/Fyuan0206/DuetMem/actions/workflows/tests.yml/badge.svg)](https://github.com/Fyuan0206/DuetMem/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)
[![MIT](https://img.shields.io/badge/License-MIT-25724A)](LICENSE)

[English](README.md) · [快速开始](#快速开始) · [框架设计](docs/architecture.md) · [评测指南](docs/benchmarks.md) · [实验结果](#实验结果)

DuetMem 帮助智能体判断过去的事实和做法在当前任务中是否仍然适用。**外显记忆**记录发生过的事件以及随时间变化的事实。**内隐记忆**保存决策策略、执行步骤和使用反馈。两条分支共用原始对话、工具结果和用户反馈作为证据。

<p align="center">
  <img src="assets/duetmem-overview.png" width="100%" alt="DuetMem 从同一份原始证据形成外显与内隐记忆。收到请求后，系统检索事件、选择事实版本、检查策略前提，并将所需原文装入工作记忆。">
</p>

## 为什么需要 DuetMem？

一位用户平时用 Premiere Pro 剪个人视频，工作项目改用 DaVinci Resolve。上次推荐的 Premiere 教程很有帮助，这次处理工作视频时还该推荐吗？DuetMem 可以保留两种偏好各自的适用范围，再核对教程推荐策略依赖的编辑软件。

| 阶段 | 处理方式 |
| --- | --- |
| 保存原文 | 抽取前先写入完整回合，区分事件发生时间与智能体获知事件的时间。 |
| 更新长期记忆 | 按时间和情境维护事实版本，为策略关联适用前提与执行结果。 |
| 按任务召回 | 检索事件与原文，选择适用的事实版本。调用方传入目标时，再检查策略。把选中的记录连同出处装入有限的上下文。 |
| 核对答案 | 评测程序对部分时间与数量问题核验原文并执行计算。符合条件的情景问题还可以补查一次，在核对引用和语义后决定是否修订首答。 |

[记忆接口](duetmem/memory/core.py) · [版本选择](duetmem/memory/select.py) · [策略反馈](duetmem/memory/procedure.py) · [答题核验](tools/cohort.py)

## 安装

在 Python 3.11 或更高版本的虚拟环境中运行以下命令。第一个示例无需数据库、模型权重或 API 密钥。

```bash
git clone https://github.com/Fyuan0206/DuetMem.git
cd DuetMem
python -m pip install -e ".[test]"
python -m examples.recall
```

## 快速开始

一位跑者更新了 5 公里个人最好成绩。下面两次查询使用相同的原文和已确认事实，分别询问当前成绩与之前的成绩。

```python
from datetime import UTC, datetime
from duetmem import DuetMem, Evidence, FactWrite

may_1 = datetime(2026, 5, 1, tzinfo=UTC)
may_10 = datetime(2026, 5, 10, tzinfo=UTC)
turns = [
    Evidence("r1", "run1", "0", "user", "My 5K best is 27:12.", may_1),
    Evidence("r2", "run2", "0", "user", "My 5K best is now 25:50.", may_10),
]
facts = [
    FactWrite("user", "5K best", "27:12", may_1, ("r1",), kind="state"),
    FactWrite("user", "5K best", "25:50", may_10, ("r2",), kind="state"),
]

memory = DuetMem(None)
for question in ("What is my 5K best?", "What was my previous 5K best?"):
    result = memory.recall_from_candidates("runner", question, turns, facts, as_of=may_10)
    fact = result.facts[0]
    print(question, fact.value, fact.evidence_ids[0])
```

```text
What is my 5K best? 25:50 r2
What was my previous 5K best? 27:12 r1
```

返回的 `Recall` 对象包含选中的事实与原文证据。[可运行示例](examples/recall.py)还会打印可以交给回答模型的上下文。`knowledge_cutoff` 限制当时可见的原文，`as_of` 指定所问事实的有效时点。

### 持久化与反馈

将 `DUETMEM_DSN` 指向可以使用 pgvector 的专用 PostgreSQL 库，运行 `python -m duetmem.demo`。[演示程序](duetmem/demo.py)会新建一份记忆库，写入两种视频编辑偏好，并检查适用的教程推荐策略。接着它会记录两次失败反馈，展示策略何时暂停。

若要从对话自动抽取记忆，使用 `ingest`。已有结构化记录时可直接调用 `retain`。调用 `recall` 时传入 `asked_at` 或 `as_of`，需要策略时再指定 `goal`。外部应用负责执行动作，并通过 `record_outcome` 记录实际结果。

## 配置

在当前终端设置所需的环境变量。变量名称见 [.env.example](.env.example)，程序不会自动加载该文件。

| 用途 | 配置 |
| --- | --- |
| 数据库演示 | `DUETMEM_DSN`。账号需具备初始化[数据库结构](duetmem/store/schema.sql)的权限。 |
| 演示中的可选模型抽取 | `DUETMEM_LLM_URL`、`DUETMEM_LLM_MODEL` 和可选的 `DUETMEM_LLM_KEY`，使用兼容 OpenAI 的聊天接口。 |
| 正式评测 | `DUETMEM_EVAL_DSN`、`DUETMEM_EVAL_URL`、`DUETMEM_EVAL_MODEL` 和可选的 `DUETMEM_EVAL_KEY`。vLLM 服务需支持 `/tokenize` 和结构化聊天输出。 |
| 数据库测试 | 将 `DUETMEM_TEST_DSN` 指向专用测试库。测试会创建并清理临时 schema。 |

默认在 CPU 上使用 `BAAI/bge-small-en-v1.5` 生成 384 维向量，使用 `cross-encoder/ms-marco-MiniLM-L-6-v2` 重排。建库和查询需使用相同的向量模型。

## 复现实验

从 [LongMemEval](https://github.com/xiaowu0162/LongMemEval) 取得 Oracle 版本，从 [LoCoMo](https://github.com/snap-research/locomo) 取得十组长对话数据。先在源码根目录安装可选依赖，离线核对数据覆盖范围。

```bash
python -m pip install -e ".[local]"
python -m tools.benchmark validate longmemeval --data data/longmemeval_oracle.json
python -m tools.benchmark validate locomo --data data/locomo10.json
```

数据库和模型服务就绪后，先跑一道 LoCoMo 问题。建库阶段读取该题所属的整组对话，答题阶段只读已建好的记忆库。

```bash
python -m tools.benchmark build locomo --data data/locomo10.json --limit 1 --output runs/locomo-banks
python -m tools.benchmark answer locomo --data data/locomo10.json --limit 1 --banks runs/locomo-banks --output runs/locomo-answers
```

全量运行时，从两条命令中都移除 `--limit 1` 并使用新的输出目录。[评测指南](docs/benchmarks.md)列出了两个基准的完整命令、输入校验值、断点续跑、固定证据回放和 `summary.json` 的读法。

## 实验结果

下表来自 V0.2.6 历史主实验。LongMemEval-Oracle 共 500 题，LoCoMo 覆盖 10 组对话中第 1 至 4 类的 1,540 题。粗体标记四种配置中的各列最高值。

| 回答模型 | Oracle 准确率（%） | LoCoMo 词级 F1 × 100 | LoCoMo BLEU-1 × 100 |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | 32.00 | 26.04 | 21.19 |
| Qwen3.5-4B | 69.60 | 32.23 | 25.87 |
| Qwen3.5-9B-FP8 | 71.80 | **43.18** | **37.39** |
| Qwen3.5-27B | **82.40** | 41.86 | 35.34 |

- **Oracle** 仅提供与答案相关的会话，开发阶段也使用过这些问题。回答模型按 [unified-v1](evals/knowledge_update/unified_judge.py) 评判自身答案。表中成绩包含两轮事后复核，9B 原判为 361/500，复核后为 359/500。命令行工具输出原判成绩。
- **LoCoMo** 按题计算词级 F1 和无平滑 BLEU-1，再取算术平均。[评分代码](tools/run_locomo.py)在本地运行。
- **记忆库**方面，前三行共用 9B-FP8 构建的记忆库，最后一行用 27B 重新建库。模型版本和重新建库都可能影响结果。问答评测没有传入行动目标，表中成绩不能衡量策略执行效果。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| [duetmem/](duetmem/) | 记忆接口、存储、模型适配与数据库演示 |
| [examples/](examples/) | 离线召回示例 |
| [tools/](tools/) | 评测命令、模型客户端、答题路由与回放 |
| [evals/knowledge_update/](evals/knowledge_update/) | 评分协议、知识更新与对照实验 |
| [tests/](tests/) | 合成样例回归测试和 PostgreSQL 集成测试 |
| [docs/](docs/) | 设计、评测配置和历史记录 |

## 测试与贡献

```bash
python -m pytest -q
python -m evals.knowledge_update.fixtures
```

提交改动前请运行以上检查。涉及行为变化时，补充可独立运行的合成用例。报告实验结果时，请记录提交版本、数据校验值、模型配置、记忆库来源及判分协议。

## 数据与隐私

记忆库和预测文件可能包含完整对话。请按用户隔离记忆库，在应用层控制访问权限，只向可信端点发送内容。请勿在提交或公开问题中包含密钥、数据集、模型缓存和实验原始输出。

## 许可证

[MIT 许可证](LICENSE) · [第三方声明](THIRD_PARTY_NOTICES.md)
