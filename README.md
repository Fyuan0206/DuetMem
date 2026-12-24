# DuetMem

[![Tests](https://github.com/Fyuan0206/DuetMem/actions/workflows/tests.yml/badge.svg)](https://github.com/Fyuan0206/DuetMem/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)](pyproject.toml)
[![MIT](https://img.shields.io/badge/license-MIT-25724A)](LICENSE)

DuetMem gives an agent two ways to use its history. **Explicit memory** tracks events and changing facts with links to the original turns. **Implicit memory** stores procedures, their prerequisites and feedback from prior use. At recall time, DuetMem selects the versions and procedures that apply to the request and fits them together with their sources into a token budget.

[中文快速开始](docs/quickstart-zh.md) · [Architecture / 架构](docs/architecture.md) · [Benchmarks](docs/benchmarks.md) · [Example](examples/recall.py)

## Try it locally

With Python 3.11 or newer, run these commands in a virtual environment.

```bash
git clone https://github.com/Fyuan0206/DuetMem.git
cd DuetMem
python -m pip install -e ".[test]"
python -m examples.recall
```

The [example](examples/recall.py) runs offline. It uses two conversation turns about a runner's personal best. Both questions see the same evidence, but ask for different versions.

| Question | Selected value | Supporting turn |
| --- | --- | --- |
| What is my 5K best? | 25:50 | `r2` |
| What was my previous 5K best? | 27:12 | `r1` |

### Recall from supplied evidence

```python
from datetime import UTC, datetime
from duetmem import DuetMem, Evidence, FactWrite, render

when = datetime(2026, 5, 10, tzinfo=UTC)
turn = Evidence("r2", "run2", "0", "user", "My 5K best is now 25:50.", when)
fact = FactWrite("user", "5K best", "25:50", when, ("r2",), kind="state")

memory = DuetMem(None)
result = memory.recall_from_candidates(
    "runner", "What is my 5K best?", [turn], [fact], as_of=when, token_budget=300,
)
print(render(result))
```

`recall_from_candidates` accepts ranked turns and supported facts from the caller. It returns evidence for the answering model. Set `knowledge_cutoff` to restrict which turns were known and `as_of` to select the effective time of a fact.

### Persist conversations

For persistent memory, point `DUETMEM_DSN` at a dedicated PostgreSQL database with pgvector available. The demo initializes the [schema](duetmem/store/schema.sql) and writes a new bank. A database role that can create the `vector` extension is required for the first run unless it is already installed. See [.env.example](.env.example) for shell variables. They are read from the environment.

```bash
python -m duetmem.demo
```

| Operation | Purpose |
| --- | --- |
| `retain` / `observe` | Store evidence, explicit records and observations about changing facts. |
| `ingest` | Write original turns, then use a supplied model to extract events, observations and optionally procedures. |
| `recall` | Search a bank and assemble evidence for a question or goal. |
| `record_outcome` | Associate feedback with a policy in a particular environment. |

Use [providers](duetmem/providers.py) for an OpenAI-compatible chat endpoint, optional 384-dimensional embeddings and cross-encoder reranking. Configure only trusted endpoints. Extraction and answering send conversation content to the configured model.

## Evaluate V0.2.6

The [benchmark guide](docs/benchmarks.md) covers LongMemEval-Oracle and LoCoMo, including dataset validation, building banks, read-only answering, scoring and fixed-context replay. These commands run from the source checkout. The wheel contains the core `duetmem` library, its SQL schema and the database demo.

```bash
python -m tools.benchmark --help
python -m pytest -q
python -m evals.knowledge_update.fixtures
```

The default suite runs without model downloads. Set `DUETMEM_TEST_DSN` for PostgreSQL integration tests in temporary schemas. One optional replay test uses an external archive. The [CI workflow](.github/workflows/tests.yml) exercises the database path with synthetic data and a simulated model on Python 3.11 and 3.12.

## License

[MIT](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md). Datasets, model weights, experiment archives and credentials are excluded.
