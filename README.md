# DuetMem

DuetMem 为 Agent 提供可追溯的长期记忆。原文回合支持事件、事实版本和经反馈验证的策略。第一阶段在共享原文候选上验证**版本选择、情境适用与证据不足**。 [第一阶段设计](DuetMem_优化设计方案.md)

## 安装与验证

需要 Python 3.11 或更高版本。常规写入和召回使用可安装 `vector` 扩展的 PostgreSQL。纯选择、装配和候选回放无需数据库。

```powershell
python -m pip install -e .
python -m unittest discover -s tests -v
```

将 `DUETMEM_DSN` 指向专用开发库后，运行 `python -m duetmem.demo`。设置 `DUETMEM_TEST_DSN` 后再运行上面的测试命令，可执行数据库集成测试。测试在独立临时 schema 中写入和清理数据。连接和模型变量见 [.env.example](.env.example)。可用 `pip install -e '.[local]'` 安装本地嵌入与重排依赖。

## 原文与结构化召回

`retain` 写入结构化记录，`ingest` 可用 OpenAI 兼容端点从对话抽取派生记忆。`recall` 返回事实证据包、匹配的策略和原文。每个事实版本及其引用原文一同装配。比较历史时，前后版本及出处在同一个预算单元内。缺少支撑或整包超限时，可回退到已检索的完整回合。原有 `facts`、`history`、`evidence` 字段可继续读取。

```python
from datetime import datetime, timezone

from duetmem import DuetMem, Evidence, FactWrite, render

when = datetime(2023, 5, 27, tzinfo=timezone.utc)
turn = Evidence("e1", "run", "1", "user", "My 5K best is 25:50.", when)
fact = FactWrite("user", "5K best", "25:50", when, ("e1",), kind="state")
memory = DuetMem(None)
result = memory.recall_from_candidates(
    "runner", "What is my 5K best?", [turn], [fact], as_of=when, token_budget=300,
)
print(render(result))
```

`recall_from_candidates` 使用调用方传入的回合和事实。`as_of` 为所问事实的有效时点，`knowledge_cutoff` 可限制回放中可见的原文。正式评测在写入前按该截止时间构建输入，并用回答模型分词器计量完整提示。

## 知识更新评测

[评测运行说明](evals/knowledge_update/README.md)包含离线用例、冻结 78 道原题候选，以及 `raw`、`latest`、`duetmem` 三组的抽取、回答和评分命令。数据集及已有 RAW-RAG 归档通过本地路径传入。回答、评分和抽取使用显式配置的模型端点。大型数据、模型权重和运行输出单独保存。
