# DuetMem 中文快速开始

DuetMem 用原始对话支撑两类长期记忆。外显记忆记录发生过的事件、事实在什么时间和情境下有效。内隐记忆记录做事的步骤、适用前提和执行反馈。召回时，系统按问题和预算选择记录，并保留可回查的原话。[架构说明](architecture.md) · [评测指南](benchmarks.md) · [返回首页](../README.md)

## 离线体验

在 Python 3.11 或更高版本的虚拟环境中运行以下命令。示例无需数据库、模型和 API 密钥。

```bash
git clone https://github.com/Fyuan0206/DuetMem.git
cd DuetMem
python -m pip install -e ".[test]"
python -m examples.recall
```

[示例](../examples/recall.py)中，跑者先后说自己的 5 公里最好成绩为 27 分 12 秒、25 分 50 秒。查询当前最好成绩时，系统选择第二条记录。追问上一次成绩时，系统选择第一条。两次打印结果都附有来源编号与对话原文。

`recall_from_candidates` 接收调用方提供的候选回合和事实。`knowledge_cutoff` 控制可见的原文，`as_of` 指定事实的有效时点。返回的 `Recall` 包含可供模型作答的证据，`render` 可将它转成文本。

## 使用数据库

在专用 PostgreSQL 库中安装 pgvector，或授予初始化账号创建 `vector` 扩展的权限。按 [.env.example](../.env.example) 在当前终端设置 `DUETMEM_DSN`，程序不会自动加载文件。运行 `python -m duetmem.demo` 可以体验事实更新、策略召回和反馈写入。每次运行都会创建独立记忆库并保留演示记录。

若同时配置 `DUETMEM_LLM_URL` 和 `DUETMEM_LLM_MODEL`，演示还会向指定模型发送抽取请求。使用 `python -m pip install -e ".[local]"` 可安装本地向量检索和重排依赖。

## 测试与评测

```bash
python -m pytest -q
python -m evals.knowledge_update.fixtures
python -m tools.benchmark --help
```

设置 `DUETMEM_TEST_DSN` 可在临时 schema 中运行数据库集成测试。正式评测请单独设置 `DUETMEM_EVAL_DSN`，先用 `validate` 核对题数，再用 `build` 建库、`answer` 只读答题。`replay` 可在不连接数据库的情况下复用首轮证据，仍需要作答模型。

评测产物含对话、问题、参考答案和模型输出。请将数据集放在 `data/`，每次运行使用 `runs/` 下的新目录。原始模型判分与经事后复核的论文成绩应分别记录。
