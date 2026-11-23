# DuetMem

DuetMem 为 Agent 提供可追溯的长期记忆。原文回合支持事件、事实版本和经反馈验证的策略。 [框架设计](docs/architecture.md) · [实验口径与结果](docs/benchmarks.md)

## V0.2.2

- 支持在原文可核对时由程序计算天数、比较事件顺序和计算数值。逐题记录校验状态、引用和回退路径。
- 直接回忆按题目所问的对象、角色和属性取证，保留回答所需的时间、单位和限定词。
- 固定原文复测以归档的最终回合顺序构建证据。同一输入可运行 `grounded` 与 `verified` 两种答题策略，按证据正文哈希核对。 [复测入口](evals/knowledge_update/README.md)

## V0.2.1

- 事件因引用无效被拒收时，具有独立日期和一手原文支持的事实可单独保留。
- 对明确要求某个事件之前或之后第一件事的问题，分别检索目标和参照事件，并保留整题检索。
- `grounded` 评测增加时间题和直接回忆题的答题提示。时间题以各自的日期基准解析相对时间，直接回忆题优先使用支持所问细节的原话。

## V0.2.0

- **时间、多会话与数量查询。** 明确的双事件排序或间隔问题分别取证，预算优先尝试能同时放入两边的整回合组合。日期查询补查指定时段并保留全局候选。计数、汇总和数量对比在重排池里优先挑选不同会话的高排名回合。证据密集问题默认允许 16 条补充原文，调用方可用 `evidence_limit` 固定上限。
- **个性化。** 根据请求主题和原文引用选择适用的偏好、约束、个人状态与相关经历。回放模式在已有候选内选择事实。两种入口都保留完整原文。
- **按证据作答。** 评测运行器按问题切换回答方式。建议题用历史依据生成条件式建议。支持的数量题先在最终装配的原文中校验计算项，再执行求和、去重计数或有方向的差值。证据缺项时说明缺口。
- **可见时间与有效时间。** `recall(..., asked_at=...)` 先按已知时间限制证据。能识别明确的目标时点时，按它选择事实版本。调用方可以同时传 `as_of` 覆盖有效时间。对回忆先前对话、事件间隔和计数，选择器保留相关原文，避免把一次状态当作汇总答案。
- **原文先写入。** 抽取或向量调用失败时，已写入的原文仍可检索，未完成的派生片段可重试。空抽取必须显式返回三个空数组。`ingest(..., include_procedures=False)` 可做只抽取事件和知识的对照，已存在的策略记录保持可读。
- **可复核的评测。** 支持原生候选和归档 RAW-RAG 候选各跑纯原文及 DuetMem。可以从既有 bank 读取观察并回放到新的评测 bank，避免再次调用抽取模型。`recall(..., trace={...})` 记录各路候选、锚点命中的回合、选中的事实及进入记忆上下文的会话。汇总时可按认知主类和答题操作查看候选到提示的完整证据覆盖。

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

## 评测与复现

[评测运行说明](evals/knowledge_update/README.md)包含 78 道知识更新题的回放、时间与多会话对照、V0.2.2 固定证据复测和裁判复核。数据集及已有 RAW-RAG 归档通过本地路径传入。回答、评分和抽取使用显式配置的模型端点。大型数据、模型权重和运行输出单独保存。
