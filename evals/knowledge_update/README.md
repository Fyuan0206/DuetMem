# Knowledge-update replay

2026-11-18. First-stage evaluation for 78 original knowledge-update questions from
the workspace's **answer-relevant-session subset** of LongMemEval-S. It compares
`raw`, `latest`, and `duetmem` using one frozen set of original conversation turns.
This is a new replay control, not a reproduction of RAW-RAG's historical 89% score.

Run commands from `ACL2027_认知记忆框架/prototype` with Python 3.11+ and the prototype
installed. In a standalone clone, run from the repository root. `python -B` avoids
generating bytecode in the source tree. Benchmark data, RAW archives and run
artifacts are local inputs and are not bundled with the repository. Pass
`freeze --dataset /path/to/longmemeval_s.json --archive /path/to/final-results.jsonl`
when outside the original workspace. The archive-dependent test skips when these
optional files are absent; all eight deterministic fixtures still run.

## Offline checks

```powershell
python -B -m unittest evals.knowledge_update.test_protocol -v
python -B -m evals.knowledge_update.fixtures
python -B -m evals.knowledge_update freeze --output evals/knowledge_update/runs/frozen
python -B -m evals.knowledge_update run --inputs evals/knowledge_update/runs/frozen --arm raw --prepare-only --byte-count --limit 3 --output evals/knowledge_update/runs/raw-smoke
```

The eight selector fixtures cover current values, a historical date, a previous
different value, achieved versus target values, default versus scoped preferences,
an applicable scope, equal-time conflicts, and an unsupported object. They use no
database or models. Their passing rate is engineering verification, never benchmark
answer accuracy. `--byte-count` counts UTF-8 bytes exactly for offline diagnostics;
it is explicitly **not a token estimator** and cannot be used for model calls.

Offline preparation produces prompts without predictions or judge scores. Use a
new output directory for each run.

## Candidate fidelity and label isolation

`freeze` joins the dataset and RAW archive by ID and checks the question text,
session alignment, duplicate IDs, and every window boundary. It uses the archived
dataset order when flattening sessions. It expands `[start_turn, end_turn)`, then
deduplicates full original turns in window-rank order. The exclusive endpoint is
defined in the pinned [RAW adapter's annotation method](https://github.com/Litmeb/RAW-RAG/blob/95639191e9547219b426710e50fe1a36235e26fc/methods/EverCore/evaluation/src/adapters/rag_adapter.py#L1503-L1520)
and its [closed-range conversion](https://github.com/Litmeb/RAW-RAG/blob/95639191e9547219b426710e50fe1a36235e26fc/methods/EverCore/evaluation/src/adapters/rag_adapter.py#L1051-L1060).
The full input manifest records source hashes and the pinned upstream URL. The
new rendered context is not asserted equal to the archived RAW prompt hash.

The snapshot includes only query/date, windows and sanitized evidence. Evidence
IDs have the form `question_id:session_id:zero_based_turn_index`. `reference`,
`answer_session_ids`, `has_answer` and abstention labels go into a separate
`labels.jsonl`. The answer path loads only `inputs.jsonl`; the scorer loads labels.
The `has_answer` coverage diagnostic measures marked-turn coverage, not proof that
all necessary reasoning evidence is present. Optional human
`sufficient_evidence_sets` can represent alternative complete support sets.

This loader deliberately supports **original questions only**. Changed questions
or inserted-history variants need separately generated snapshots. Do not reuse an
original question's archived windows and report that as end-to-end retrieval on
the new question. Keep base questions and all their variants in one split.

## Shared extraction and live answering

Live calls require explicitly configured loopback endpoints. An SSH-forwarded
local endpoint is supported. The code does not discover credentials, connect to
servers on import, download models, or run extraction automatically.

```powershell
$env:DUETMEM_EVAL_URL = 'http://127.0.0.1:8000/v1'
$env:DUETMEM_EVAL_MODEL = 'your-loaded-qwen-model'
# Optional: DUETMEM_EVAL_KEY, supplied by your environment.
# Set DUETMEM_EVAL_DSN to a dedicated development database before extract.
$tokenizer = 'E:/local-models/your-qwen-tokenizer'
python -B -m evals.knowledge_update extract --inputs evals/knowledge_update/runs/frozen --tokenizer $tokenizer --output evals/knowledge_update/runs/extracted
python -B -m evals.knowledge_update run --inputs evals/knowledge_update/runs/frozen --arm raw --tokenizer $tokenizer --output evals/knowledge_update/runs/raw
python -B -m evals.knowledge_update run --inputs evals/knowledge_update/runs/frozen --claims evals/knowledge_update/runs/extracted/claims.jsonl --arm latest --tokenizer $tokenizer --output evals/knowledge_update/runs/latest
python -B -m evals.knowledge_update run --inputs evals/knowledge_update/runs/frozen --claims evals/knowledge_update/runs/extracted/claims.jsonl --arm duetmem --tokenizer $tokenizer --output evals/knowledge_update/runs/duetmem
```

Install the eval dependencies with `python -m pip install -e '.[eval]'`. Live
commands require a local tokenizer directory. The model's
chat template counts the **entire request**, including question, instructions,
formatting, source IDs and the generation prefix. `--context-limit` defaults to
32768 and reserves `--max-output 2000`; thinking is disabled. The same answer
template, retry policy and output schema are used for all arms. Out-of-context
requests, truncated responses and invalid citations fail explicitly after bounded
retries; they are not converted to wrong answers or blank successes. Tokenizer
files, implementation, prompts and input fingerprints are recorded. A served
model name is not a proof of weight identity: record deployment/weights separately
when using these runs for scientific comparison.

`extract` initializes the configured prototype schema and writes to a fresh UUID
bank per question, using only visible frozen candidate turns in chronological
order. It saves raw observation claims and confirmed fact versions once, for both
structured arms, plus observation origins and refused records. No embeddings are
needed for this fixed-candidate experiment. Banks are retained for inspection; the
runner never drops them. Failed retries may leave a partial bank; resuming creates
a new one for an unfinished question. Completed per-question checkpoints are
reused only when the run manifest matches. `--resume` never overwrites old archives.

Alternatively supply audited shared claims JSONL:

```json
{"question_id":"example","candidate_hash":"hash from inputs.jsonl","claims":[{"subject":"user","attribute":"5K best","kind":"state","value":"25:50","valid_from":"2023-05-27T00:00:00+00:00","scope":{},"evidence_ids":["example:session:0"]}],"versions":[{"subject":"user","attribute":"5K best","kind":"state","value":"25:50","valid_from":"2023-05-27T00:00:00+00:00","valid_to":null,"scope":{},"evidence_ids":["example:session:0"]}]}
```

`latest` consumes raw `claims`, not C's consolidated output. Its weak baseline key
is `(subject, attribute)`; it ignores `kind` and `scope` and uses maximum eligible
`valid_from`. DuetMem consumes `versions`. If versions are absent, supplied raw
claims are treated as accepted facts for selector diagnostics; such a run does
not evaluate extraction confirmation or independent-support learning. References
outside the frozen pool are rejected for both arms. Optional `--query-specs`
JSONL permits `question_id`, `subject`, `attribute`, `kind`, `context`, `query_object`
only; use the same file for all arms and report these as manually supplied selector
conditions, separately from unassisted natural-query results.

## Scoring and metrics

```powershell
python -B -m evals.knowledge_update score --predictions evals/knowledge_update/runs/raw/predictions.jsonl --labels evals/knowledge_update/runs/frozen/labels.jsonl --tokenizer $tokenizer --output evals/knowledge_update/runs/raw-score
# Repeat score for latest and duetmem, then:
python -B -m evals.knowledge_update summarize --results evals/knowledge_update/runs/raw-score/results.jsonl evals/knowledge_update/runs/latest-score/results.jsonl evals/knowledge_update/runs/duetmem-score/results.jsonl --labels evals/knowledge_update/runs/frozen/labels.jsonl --output evals/knowledge_update/runs/comparison.json
```

The scorer imports the bundled, byte-identical `unified_judge.py` snapshot of the
workspace's `unified-v1` prompt and strict parser, and verifies its archived SHA256
(`57f16ac0ba97d1041d00fd73de3d48265f1305eea6de353394fa00ed1441be3d`). The original
source was `实验/results/unified/unified-v1-20261104/code/judge_prompts.py`; it is
unmodified. The method name is
not passed to the judge. It reports accuracy only for actual graded predictions,
counts prepared/answered/graded separately, and preserves abstention cases. A
prepared prompt has no accuracy. Paired wins compare common graded IDs and reject
different candidate hashes. Annotation coverage, complete sufficient-set coverage
and citation coverage are separate diagnostics. No valid-version accuracy is
claimed for the 78 original questions without additional version annotations;
the eight fixtures are reported separately. No confidence interval or causal claim
is inferred from these smoke checks. For derived tasks, add audited version labels
and base-question-group resampling before reporting mechanism statistics.

Each live stage saves per-question checkpoints and `api-usage.jsonl` with phase,
attempt, elapsed time and provider-reported usage. Missing usage remains missing.
Extraction failures and refusal counts must be reviewed before comparing arms.
The three-arm experiment isolates organization and selection under frozen evidence;
it does not measure improvements in candidate retrieval, full-history scaling,
embedding cost, or the original RAW-RAG prompt.
