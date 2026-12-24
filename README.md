# DuetMem

**Explicit and implicit memory for long-running conversational agents**

[![Tests](https://github.com/Fyuan0206/DuetMem/actions/workflows/tests.yml/badge.svg)](https://github.com/Fyuan0206/DuetMem/actions/workflows/tests.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)
[![MIT](https://img.shields.io/badge/License-MIT-25724A)](LICENSE)

[中文说明](README_zh.md) · [Quick start](#quick-start) · [Benchmarks](docs/benchmarks.md) · [Results](#results)

DuetMem helps agents decide which past facts and actions still apply. It keeps **explicit memory** of events and changing facts alongside **implicit memory** of procedures and their outcomes. Both branches point back to the original conversations, tool results and feedback.

<p align="center">
  <img src="assets/duetmem-overview.png" width="100%" alt="DuetMem forms explicit and implicit memories from shared evidence. At query time it retrieves events, selects fact versions, checks policies and packs supporting turns into working memory.">
</p>

## Why DuetMem?

Suppose a user edits personal videos in Premiere Pro and starts using DaVinci Resolve at work. A recommendation that helped on a personal project may be wrong for a work request. DuetMem keeps the scope of each preference and can check the editor a procedure requires before recommending it again.

| Stage | What DuetMem does |
| --- | --- |
| Record evidence | Save each turn before extraction. Distinguish when an event happened from when the agent learned about it. |
| Update memory | Track changes in facts over time and across contexts. Link a procedure to its prerequisites and observed outcomes. |
| Recall for a task | Retrieve events and raw turns, select applicable fact versions and check procedures when the caller supplies a goal. Pack the selected records with their sources into a token budget. |
| Check an answer | The benchmark runner verifies supported calculations against evidence. For eligible questions it can request one more lookup and check a proposed revision before accepting it. |

[Memory API](duetmem/memory/core.py) · [Version selection](duetmem/memory/select.py) · [Policy feedback](duetmem/memory/procedure.py) · [Answer verification](tools/cohort.py)

## Installation

Use Python 3.11 or newer in a virtual environment. The first example runs without a database, model weights or API key.

```bash
git clone https://github.com/Fyuan0206/DuetMem.git
cd DuetMem
python -m pip install -e ".[test]"
python -m examples.recall
```

## Quick start

A runner improves their personal best. Ask for the current and previous times using the same two turns and the same two accepted facts.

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

The returned `Recall` object contains the selected records and evidence. The [runnable example](examples/recall.py) also prints the context an answering model would receive. Use `knowledge_cutoff` to restrict what was known and `as_of` to select the effective time of a fact.

### Persistent memory and feedback

Set `DUETMEM_DSN` to a dedicated PostgreSQL database with pgvector available and run `python -m duetmem.demo`. The [demo](duetmem/demo.py) creates a fresh bank, records the two editing preferences and checks which tutorial policy applies. It then records two failed uses so you can see the policy become suspended.

Use `ingest` for model-assisted extraction or `retain` for records you already have. Call `recall` with `asked_at` or `as_of` and supply a `goal` to request procedures. Your application executes the action and reports its outcome through `record_outcome`.

## Configuration

Export variables in your shell. [.env.example](.env.example) documents the names. DuetMem does not load a file automatically.

| Task | Settings |
| --- | --- |
| Database demo | `DUETMEM_DSN`. The database role must be able to initialize the [schema](duetmem/store/schema.sql). |
| Optional extraction in the demo | `DUETMEM_LLM_URL`, `DUETMEM_LLM_MODEL` and optional `DUETMEM_LLM_KEY` for an OpenAI-compatible chat endpoint. |
| Benchmark runs | `DUETMEM_EVAL_DSN`, `DUETMEM_EVAL_URL`, `DUETMEM_EVAL_MODEL` and optional `DUETMEM_EVAL_KEY`. The vLLM server must support `/tokenize` and structured chat completions. |
| Database tests | `DUETMEM_TEST_DSN` for a dedicated test database. Tests create and remove temporary schemas. |

The default CPU retriever uses `BAAI/bge-small-en-v1.5` with 384-dimensional embeddings and `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking. Use the same embedding model to build and query a bank.

## Reproducing the experiments

Obtain [LongMemEval-Oracle](https://github.com/xiaowu0162/LongMemEval) and [LoCoMo](https://github.com/snap-research/locomo) separately. From the source checkout, install the optional retrieval dependencies and check dataset coverage offline.

```bash
python -m pip install -e ".[local]"
python -m tools.benchmark validate longmemeval --data data/longmemeval_oracle.json
python -m tools.benchmark validate locomo --data data/locomo10.json
```

Once the database and model service are ready, try a single LoCoMo question. The build reads its conversation. The answer stage opens the completed bank read-only.

```bash
python -m tools.benchmark build locomo --data data/locomo10.json --limit 1 --output runs/locomo-banks
python -m tools.benchmark answer locomo --data data/locomo10.json --limit 1 --banks runs/locomo-banks --output runs/locomo-answers
```

For a full run, remove both limits and use new output directories. The [benchmark guide](docs/benchmarks.md) covers both datasets, file checksums, resuming interrupted runs, replaying fixed evidence and interpreting `summary.json`.

## Results

Historical V0.2.6 results on 500 LongMemEval-Oracle questions and 1,540 LoCoMo questions across ten conversations (categories 1–4). Bold marks the highest value in each column among these four configurations.

| Answering model | Oracle accuracy (%) | LoCoMo word F1 × 100 | LoCoMo BLEU-1 × 100 |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | 32.00 | 26.04 | 21.19 |
| Qwen3.5-4B | 69.60 | 32.23 | 25.87 |
| Qwen3.5-9B-FP8 | 71.80 | **43.18** | **37.39** |
| Qwen3.5-27B | **82.40** | 41.86 | 35.34 |

- **Oracle** supplies the answer-relevant sessions and was used for development. The answering model also judged its answers using [unified-v1](evals/knowledge_update/unified_judge.py). The table includes two rounds of post-hoc review. At 9B, 361/500 raw grades became 359/500 after review. The CLI reports raw grades.
- **LoCoMo** uses mean word-level F1 and unsmoothed BLEU-1 over individual answers. The [scoring code](tools/run_locomo.py) runs locally.
- **Memory banks** were built with 9B-FP8 for the first three rows and rebuilt with 27B for the last row. Model revisions and fresh builds can change the numbers. The QA runs did not supply an action goal, so these scores do not measure policy execution.

## Repository layout

| Path | Contents |
| --- | --- |
| [duetmem/](duetmem/) | Memory API, storage, model providers and database demo |
| [examples/](examples/) | Offline recall example |
| [tools/](tools/) | Benchmark CLI, model client, answer routing and replay |
| [evals/knowledge_update/](evals/knowledge_update/) | Evaluation protocol, scoring and controlled comparisons |
| [tests/](tests/) | Synthetic regression and PostgreSQL integration tests |
| [docs/](docs/) | Architecture, evaluation settings and historical notes |

## Testing and contributing

```bash
python -m pytest -q
python -m evals.knowledge_update.fixtures
```

Run these checks before opening a pull request. Include a small synthetic case for behavior changes. For a benchmark result, record the code revision, data checksum, model settings, bank provenance and grading protocol.

## Data and privacy

Memory banks and prediction files can contain complete conversations. Use a separate bank per user, enforce access in your application and send content only to trusted endpoints. Keep credentials, datasets, model caches and experiment outputs out of commits and issue reports.

## License

[MIT License](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
