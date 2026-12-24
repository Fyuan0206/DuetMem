# V0.2.6 benchmark guide

Run `python -m tools.benchmark` from the repository root. The [shared answer path](../tools/cohort.py) uses `grounded_retry` and defaults to `--episodic-mode react`. A question can trigger a checked calculation or a review with at most one supplemental retrieval. The review reuses the answering model. These QA runs do not test execution of stored procedures.

## 1. Check the inputs offline

Obtain the data from [LongMemEval](https://github.com/xiaowu0162/LongMemEval) and [LoCoMo](https://github.com/snap-research/locomo). Keep the files locally. Use the **Oracle** input containing answer-relevant sessions for the LongMemEval comparison. The CLI reads the supplied history as-is.

```bash
python -m tools.benchmark validate longmemeval --data data/longmemeval_oracle.json
python -m tools.benchmark validate locomo --data data/locomo10.json
```

| Input | Banks | Sessions | Turns | Questions |
| --- | ---: | ---: | ---: | ---: |
| LongMemEval-Oracle | 500 | 948 | 10,960 | 500 |
| LoCoMo, categories 1–4 | 10 | 272 | 5,882 | 1,540 |

Validation prints the file digest and counts. Historical input SHA-256 values are `5a6a52e1a98f85eb70dcbd6c353ee116fe5f1c1c43dd7c63afa783b9a2f41a3e` for Oracle and `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` for LoCoMo. Formatting changes can change a digest. The CLI also accepts smaller compatible inputs for diagnostics.

## 2. Configure the database and inference service

Install local retrieval dependencies with `python -m pip install -e ".[local]"`. Set the following variables in the shell. See [.env.example](../.env.example).

| Variable | Value |
| --- | --- |
| `DUETMEM_EVAL_DSN` | Dedicated PostgreSQL database with pgvector. Build initializes tables. Answer uses read-only transactions. |
| `DUETMEM_EVAL_URL` | vLLM base URL ending in `/v1`. The default is `http://127.0.0.1:8000/v1`. |
| `DUETMEM_EVAL_MODEL` | Exact model name returned by the service, default `Qwen3.5-9B-FP8`. |
| `DUETMEM_EVAL_KEY` | Optional bearer token supplied in the environment. |

The [client](../tools/model_client.py) uses `/tokenize` for prompts and strings and `/v1/chat/completions` for structured generation. Serve a model with JSON object and JSON schema support, usage reporting and the appropriate chat template. Defaults are a 32,768-token context, 2,000 output tokens, temperature 0, top-p 1 and thinking disabled. Use `--model`, `--context-limit` and `--max-tokens` for other configurations.

The CPU retrieval defaults are `BAAI/bge-small-en-v1.5` (384 dimensions) and `cross-encoder/ms-marco-MiniLM-L-6-v2`. Use `--embedder` and `--reranker` to supply local model directories. Model names can trigger downloads. Use the same embedding model for writing and reading a bank.

## 3. Build and answer

Start with one question per dataset. Remove `--limit 1` from **both** commands and choose fresh output directories for a full run. Each build stores original turns, then extracts records in segments of up to 3,000 characters with procedure extraction enabled. Waiting for the build to finish ensures the answer stage can check the complete bank index.

```bash
python -m tools.benchmark build longmemeval --data data/longmemeval_oracle.json --limit 1 --output runs/oracle-banks
python -m tools.benchmark answer longmemeval --data data/longmemeval_oracle.json --limit 1 --banks runs/oracle-banks --output runs/oracle-answers

python -m tools.benchmark build locomo --data data/locomo10.json --limit 1 --output runs/locomo-banks
python -m tools.benchmark answer locomo --data data/locomo10.json --limit 1 --banks runs/locomo-banks --output runs/locomo-answers
```

- Oracle uses one bank per question and the end of the question day as its visibility cutoff. `grounded_direct_scoped_v1` handles recent values and list requests. Only the judge sees the reference.
- LoCoMo uses a shared bank per conversation. Both speakers' statements count as firsthand observations. Original QA indices are retained, category 5 is excluded, and `grounded_direct_v1` uses source-calendar timestamps. [Adapter and lexical scoring](../tools/run_locomo.py)
- A build writes `manifest.json` and a completed `banks.json` index. An answer run writes per-question checkpoints under `answers/`, `api-usage.jsonl`, `final-results.jsonl` and `summary.json`. These files can contain sensitive dialogue and labels. Keep them outside version control.
- Repeat an interrupted command with `--resume`. The implementation, inputs, question selection and recorded settings must match. A saved prediction can be graded without regenerating it. Use one process per output directory.
- Select individual questions with repeated `--question-id`. To divide answering across workers, use a complete shared build, `--split N` and a distinct `--shard 0` through `--shard N-1` and output directory for each worker. Each summary covers only that shard.
- `--episodic-mode off` disables review, `review` limits review to existing evidence and `react` allows a supplemental lookup. `--preserve-answer` keeps the original prompt for a control. `--group-evidence` enables an experimental grouping path.

## 4. Replay first-round evidence

For LongMemEval, point `--archive` at a completed answer JSONL. Restrict the selection to rows with ungrouped evidence and no supplemental turns. Running the initial answer step with `--episodic-mode review` avoids supplemental turns. Replay checks the original evidence IDs, rendered context hash and citations. It still calls the model, but needs no database or local retriever.

```bash
python -m tools.benchmark replay longmemeval --data data/longmemeval_oracle.json --archive runs/oracle-answers/final-results.jsonl --limit 1 --episodic-mode review --output runs/oracle-replay
```

The stored output policy is restored when present. Older archives without that field use the direct policy. For controls on original turns alone, see [knowledge-update replay](../evals/knowledge_update/README.md).

## Interpreting results

`summary.json` reports fractions. Oracle uses the answering model with the [unified-v1 judge](../evals/knowledge_update/unified_judge.py). LoCoMo averages per-question token F1 and unsmoothed BLEU-1, with normalization and clipped unigram overlap. Multiply by 100 for the table below.

| Historical run | Oracle accuracy after review | LoCoMo F1 | LoCoMo BLEU-1 |
| --- | ---: | ---: | ---: |
| Qwen3.5-9B-FP8 | 71.80 | 43.18 | 37.39 |
| Qwen3.5-27B | 82.40 | 41.86 | 35.34 |

The 9B run reused Oracle banks built with V0.2.1 and LoCoMo banks built with V0.2.5. The 27B run rebuilt its banks with 27B. Oracle scores include two rounds of post-hoc review of exact matches and numerical discrepancies. For 9B the raw judge score was 361/500 and the reviewed score was 359/500. The CLI reports raw grades and never applies historical corrections. New builds, model revisions, inference settings and retries may change results. Oracle contains selected evidence sessions and was used for development. Its scores do not measure retrieval over full distractor histories.

[Earlier benchmark records](benchmarks-legacy.md) · [Architecture](architecture.md) · [Back to DuetMem](../README.md)
