# Knowledge-update replay

For new LongMemEval and LoCoMo runs use the [V0.2.6 benchmark guide](../../docs/benchmarks.md).
The commands below cover controlled historical experiments. They require a local
archive with the specified fields. Neither the datasets nor the archives are bundled.

The default cohort covers 78 knowledge-update questions from LongMemEval-Oracle.
It compares `raw`, `latest` and `duetmem` on a single frozen pool of original conversation
turns. Temporal and multi-session cohorts and native candidate snapshots are optional.
Run commands from the repository root with Python 3.11+ and DuetMem installed.
Pass `--dataset` and `--archive` to override `data/longmemeval_s.json` and
`data/raw-rag-results.jsonl`. The archive integration test skips if either is absent.

## Offline checks

```powershell
python -B -m unittest evals.knowledge_update.test_protocol -v
python -B -m evals.knowledge_update.fixtures
# The next two checks also require the local dataset and RAW-RAG archive.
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

## V0.2 four-cell replay

Freeze both sources using the same dataset, cohort and visibility. This example
selects all temporal and multi-session questions (266 in the local dataset); pass
the same `--question-ids cohort.json` JSON array to both commands for a smaller
diagnostic cohort. The native export must come from a fresh recall trace before
prompt-budget trimming, rather than from the final evidence already in a prompt.

```powershell
python -B -m evals.knowledge_update freeze --dataset $dataset --archive $archive --question-types temporal-reasoning multi-session --visibility day-end --output runs/v02-raw-pool
python -B -m evals.knowledge_update freeze --dataset $dataset --native-candidates runs/native-candidates.jsonl --question-types temporal-reasoning multi-session --visibility day-end --output runs/v02-native-pool
```

`freeze` defaults to exact question time. `--visibility day-end` explicitly permits
all messages through 23:59:59.999999 UTC on that day; it does not change the date in
the answer prompt. Both sources must use the same policy. Native JSONL rows contain
`question_id`, `question`, optional matching `as_of`/`knowledge_cutoff`, and a ranked
`candidates` list of serialized original `Evidence`. Every evidence ID, text,
role, session, turn and timestamp is checked against the dataset. Invented or
modified text, unavailable turns and mismatched questions are rejected.

The companion `python -m evals.knowledge_update.replay_bank capture` reads existing
banks using `DUETMEM_SOURCE_DSN` and writes native candidate JSONL. Its `project`
command reads `--inputs <frozen-directory>` and the same source banks, then writes
fresh UUID banks under a dedicated `DUETMEM_REPLAY_DSN`, reapplying only cached
observations supported inside that candidate pool. Neither command calls an LLM;
source banks remain read-only. See each command's `--help` for required existing
result paths and capture selection options. Run `project` separately for both
pools and use each resulting `claims.jsonl` with its matching frozen input.
Filtering consolidated versions from a global bank is insufficient: their
confirmation or validity bounds may depend on observations outside the pool.

For a small cohort, put its shared IDs in `runs/cohort.json` and pass the IDs to
the capture helper in PowerShell. Use the same cohort when freezing both pools.

```powershell
$ids = Get-Content runs/cohort.json -Raw | ConvertFrom-Json
$idArgs = foreach ($id in $ids) { '--question-id'; $id }
python -B -m evals.knowledge_update.replay_bank capture --dataset $dataset --existing-results $v01Results @idArgs --evidence-limit 16 --output runs/native-candidates.jsonl
python -B -m evals.knowledge_update.replay_bank project --existing-results $v01Results --inputs runs/v02-native-pool --output runs/v02-native-claims/claims.jsonl
python -B -m evals.knowledge_update.replay_bank project --existing-results $v01Results --inputs runs/v02-raw-pool --output runs/v02-raw-claims/claims.jsonl
```

Set `$v01Results` to the archived graded JSONL with `bank_id`. Capture defaults
to keyword retrieval. Supply both local `--embedder` and `--reranker` model
directories to include vector retrieval and reranking. Match the visibility
policy used to freeze the pools. Capture recomputes candidates with V0.2 recall
even when the bank was built by V0.1. The captured render is diagnostic, while
the answer arms use the shared tokenizer to enforce their precise budget.

## Answer policy and independent review

`--answer-policy verified` selects the V0.2.2 policy. Supported temporal
questions bind event dates to original turns and compute the day difference or
ordering in code. Supported arithmetic questions bind pre-numbered original
spans to the requested items. The runner records verification and uses one
fallback answer on the same evidence when a verified result is unavailable.

`--answer-policy grounded` selects the V0.2.1 answering policy. It chooses an
answering mode from the question and time. Personalization uses a separate prompt that asks for
a recommendation, its personal basis, and any unverified conditions. Supported
arithmetic questions use model-assisted operand extraction from the final prompt
and a deterministic computation. The output records the arithmetic specification,
validated operands, source IDs and gaps. A required operand missing from the
prompt produces a partial or insufficient-evidence result. Other aggregate
questions account for each required item and any gaps. Temporal questions use
the question date and each source turn's session date to resolve relative times,
with a calendar hint when the planner infers a window. The model checks event
order and intervals against the source turns. Direct lookups prioritize the
requested detail and preserve relevant qualifiers.

Use `--answer-policy legacy` to keep the generic answer prompt on the same
candidate input. Compare policies in separate run and summary directories.
Keep the candidate pool, selector settings, answer model, output cap and token
budget fixed. For prompt-only attribution, also check that the included evidence
IDs and excerpts match. `--prepare-only` exposes the selected prompt and modes
without calling the answer or extraction model. `--byte-count` is an offline
budget diagnostic.

Native captures can preserve the ranked IDs for separate evidence anchors after
freezing. All imported IDs must refer to the same verified original turns.
An archived pool can only supply turns available in that pool.

The separate `python -B -m evals.knowledge_update.audit` command exports blinded
review packets and joins review decisions into a new report. The original
`unified-v1` judgement stays in the record. Unambiguous numeric equivalence is
reported as independent evidence for review. Run `audit export --help` and
`audit collect --help` for the file arguments.

For each frozen source, run `raw` and `duetmem` with the same tokenizer, model,
query plan, template and budget, then score and summarize all four outputs:

```powershell
python -B -m evals.knowledge_update run --inputs runs/v02-raw-pool --arm raw --limit 266 --tokenizer $tokenizer --output runs/v02-raw-raw
python -B -m evals.knowledge_update run --inputs runs/v02-raw-pool --claims runs/v02-raw-claims/claims.jsonl --arm duetmem --limit 266 --tokenizer $tokenizer --output runs/v02-raw-duetmem
# Repeat with v02-native-pool and its own projected claims for the other two cells.
```

The default `run`/`extract --limit` remains 78; set it explicitly for larger
cohorts. Offline `--prepare-only --byte-count` can validate all four prompts without
model or database calls once snapshots and claims exist. It produces no accuracy.
Every prepared row records source, candidate/query/plan/protocol hashes, candidate
and retained evidence IDs, selected facts, bundle count and unsupported status.
Cache reuse requires the exact snapshot hash and candidate source. Two sources may
have different candidate and claim hashes; arms within one source must share them.
The report rejects changed query/visibility, effective plan, answering or judging
protocols and reports four one-factor paired contrasts. It omits diagonal contrasts
that change both candidate source and representation. Historical 309/500 and 445/500
scores must not be inserted into these newly controlled replay cells.

## V0.2.4 grounded arithmetic retry

`run` defaults to `--answer-policy grounded_retry`. It first executes the
V0.2.1 grounded policy, including its original operand extraction. Only an
incomplete arithmetic result is eligible for a second request. The program
checks the final first-hand evidence, sends the eligible source spans within
the remaining context budget, and accepts a complete, cited calculation
consistent with the original operands. A failed check keeps the first result.
Each arithmetic row records the initial status, repair status and answer path.
Use `--answer-policy grounded` to run the control on the same frozen inputs.

To measure the incremental change on the actual V0.2.1 native archive, run
the command below with its pinned dataset, archived results and the original
Qwen vLLM endpoint. It reuses the first answer and recovers the exact original
turns needed by the added calculation. Only changed predictions incur a new
unified-v1 judgement. The paired summary reports wins, losses, reused grades
and additional model usage. Use a fresh output directory.

```powershell
python -B -m evals.knowledge_update.native_retry --dataset $dataset --archive $archive --output runs/v024-native-paired --base-url http://127.0.0.1:8002/v1
```

### Recall answer routing (2026-11-25)

`grounded_retry` no longer sends every plain recall question through a single
lookup prompt. `duetmem.memory.answering` classifies the question from its own
wording and selects a V0.2.4-authored prompt:

| Question shape | Prompt | Requirement |
| --- | --- | --- |
| State or version cue (`now`, `still`, `moved`, `relocated`, `same ... as`, ...) | `REVISION_RECALL` | latest applicable first-hand statement |
| Attribute lookup (`Where/Who ...`, `name of ...`) | `ENTITY_RECALL` | complete title, name, place, date, list or link |
| Ordinary recall, including lists, schedules and sequences | `ORDINARY_RECALL` | every supported item in the stated order |

The three prompts share the grounded JSON contract. Routing reads only the
question; it never reads evaluation labels. Earlier versions are behavior
references only: no code is imported from `lab/V0.1.0` and no prompt text is
reused. The `grounded` policy keeps the original lookup prompt as the control.
The run manifest records all three recall templates because the selected
template varies per question.

### P0 routing and calculation fixes (2026-11-25)

`grounded_retry` now routes numerical questions to verified calculation paths
instead of plain recall:

| Question form | Path | Check |
| --- | --- | --- |
| `how many ...` entity inventory (excluding time units and frequencies) | `arithmetic` `count` | distinct items per session, period-filtered when a window is named |
| `how much ... spend/pay/earn on X` | `arithmetic` `sum_all` | every quoted amount bound to the item or its session |
| `how long ...` / `how many days\|weeks\|months ago` / `between ... and ...` | `temporal_compute` | dates resolved against the original turns; relative holidays (Black Friday, Thanksgiving, ...) and an optional model-supplied `resolved_date` are accepted |
| `this year/month/week`, `the past year/month/week`, named months | explicit window in the plan | operands outside the window are rejected |

`tools/cohort.py` executes the `temporal_compute` / `integration_compute`
extraction and the arithmetic extraction, then derives the answer in code. If
the verification is incomplete or the extraction is malformed, the driver
falls back to the grounded answer prompt instead of returning an "unknown"
answer. Malformed arithmetic rows are skipped individually; a JSON-number
amount, a missing optional slot/group, or an extraction-supplied slot on a
plain count no longer discards the whole extraction.

`tools/cohort.py` lives outside `duetmem/` and `evals/knowledge_update/` so it
does not participate in `implementation_hash`.

## V0.2.3 structured answering

Select `--answer-policy structured` to use indexed date evidence, verified
duration sums and counts, and one bounded repair on the same evidence. The
result records the initial verification status, repair status and available
operand diagnostics. For an incomplete calculation, the output carries the
supported subtotal or specific gaps.

Use the same `--inputs` directory for `grounded`, `verified` and `structured`,
with a fresh output directory per policy. Verify the paired
`evidence_context_sha256` before interpreting score changes. The fixed replay
uses the original turns recorded in the archive; the full native prompt can
also include selected facts and events.

## V0.2.2 fixed evidence replay

Freeze the V0.2.1 archive's final evidence IDs against the original dataset. The
tool preserves their recorded order, text, roles and session dates. It renders a
new block of original turns with the archive's day-end visibility cutoff. The
historical answer context also contained structured memory, which the archive
trace does not contain. Its `archived_memory_sha256` is retained for provenance.
The new block has its own `evidence_block_sha256`.

```powershell
# $archive points to the V0.2.1 final-results.jsonl containing recall_trace.
python -B -m evals.knowledge_update.fixed_replay --dataset $dataset --archive $archive --answer-mode arithmetic --output runs/v021-arithmetic-fixed
python -B -m evals.knowledge_update.fixed_replay --dataset $dataset --archive $archive --question-type temporal-reasoning --operation time_interval --cognitive-labels $cognitiveLabels --output runs/v021-interval-fixed
```

The first command selects the eight questions answered in `arithmetic` mode by
V0.2.1. The second uses the offline cognitive classification to select the 62
time-interval questions. For an explicit cohort, pass `--question-ids cohort.json`
with a JSON array of IDs. The tool writes source and file hashes to `manifest.json`.
Runtime inputs are in `inputs.jsonl`. Reference answers and evidence annotations
are in `labels.jsonl`, which the answering stage does not load.

For each cohort, use the same fixed input directory in both policy arms. The
example below prepares the eight arithmetic questions without model calls and
uses a byte limit for the offline check.

```powershell
python -B -m evals.knowledge_update run --inputs runs/v021-arithmetic-fixed --arm raw --answer-policy grounded --prepare-only --byte-count --context-limit 200000 --output runs/v021-arithmetic-grounded
python -B -m evals.knowledge_update run --inputs runs/v021-arithmetic-fixed --arm raw --answer-policy verified --prepare-only --byte-count --context-limit 200000 --output runs/v021-arithmetic-verified
```

The paired rows must have matching `evidence_context_sha256` and final evidence
IDs. No retrieval, fact selection or trimming runs in this replay. If the fixed
block cannot fit the base answer request, the run fails. An oversized structured
request records that it used the fallback answer request. For live comparisons,
use the same configured model, tokenizer and token limit in both arms. A comparison of these
arms measures answer policy on the reconstructed context. The archived V0.2.1
scores describe the original run on its own full context.

Run `score` on each arm with the same `labels.jsonl`, then pass both result
files to `summarize --results`. The summary checks frozen evidence and answering
controls before pairing, and reports verification states, fallback rates and
changes in correctness by policy.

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
needed for this fixed-candidate experiment. `include_procedures=False` is recorded
in the extraction manifest: these QA arms do not consume procedures. Banks are retained for inspection; the
runner never drops them. Failed retries may leave a partial bank; resuming creates
a new one for an unfinished question. Completed per-question checkpoints are
reused only when the run manifest matches. `--resume` never overwrites old archives.

Alternatively supply audited shared claims JSONL:

```json
{"question_id":"example","candidate_source":"raw_archive","candidate_hash":"hash from inputs.jsonl","claims":[{"subject":"user","attribute":"5K best","kind":"state","value":"25:50","valid_from":"2023-05-27T00:00:00+00:00","scope":{},"evidence_ids":["example:session:0"]}],"versions":[{"subject":"user","attribute":"5K best","kind":"state","value":"25:50","valid_from":"2023-05-27T00:00:00+00:00","valid_to":null,"scope":{},"evidence_ids":["example:session:0"]}]}
```

`latest` consumes raw `claims`, not C's consolidated output. Its weak baseline key
is `(subject, attribute)`; it ignores `kind` and `scope` and uses maximum eligible
`valid_from`. DuetMem consumes `versions`. If versions are absent, supplied raw
claims are treated as accepted facts for selector diagnostics; such a run does
not evaluate extraction confirmation or independent-support learning. References
outside the frozen pool are rejected for both arms. `run --query-plan automatic`
is the V0.2 default: the core planner sees only the question and its original date.
Its target time, context and query object are applied consistently to all arms;
`raw` retains the full candidate pool, and the weak `latest` selector still ignores
scope and object. Subqueries and time ranges are logged but cannot change frozen
candidate retrieval. Use `--query-plan none` to omit automatically populated selector
fields. Intent-aware selection and assembly still run on the question text.
Optional `--query-specs` JSONL permits `question_id`, `subject`, `attribute`, `kind`,
`context`, `query_object`, `target_at` and `provenance` only. A provenance object has
`kind: manual|automatic|none` and may explain its origin. Use the same file for all
cells and report manual selector conditions separately from automatic planning.
Reference answers and benchmark annotations are rejected as query-spec fields.
Selection target time and evidence availability cutoff remain separate; historical
targets never change the question date shown to the answerer.

## Scoring and metrics

```powershell
python -B -m evals.knowledge_update score --predictions evals/knowledge_update/runs/raw/predictions.jsonl --labels evals/knowledge_update/runs/frozen/labels.jsonl --tokenizer $tokenizer --output evals/knowledge_update/runs/raw-score
# Repeat score for latest and duetmem, then:
python -B -m evals.knowledge_update summarize --results evals/knowledge_update/runs/raw-score/results.jsonl evals/knowledge_update/runs/latest-score/results.jsonl evals/knowledge_update/runs/duetmem-score/results.jsonl --labels evals/knowledge_update/runs/frozen/labels.jsonl --output evals/knowledge_update/runs/comparison.json
```

Pass `--cognitive-labels <path>/longmemeval_s_认知分类.jsonl` to `summarize` to
group each arm by cognitive primary category and by operation. A question counts
once under its primary category and once under each of its operation tags. The
summarizer checks question IDs, available question text, benchmark type, and
abstention status. A full classification file can cover a smaller replay cohort.
Only `summarize` reads the classification and records its SHA-256.

Each group reports graded accuracy, counts of questions flagged for annotation
review, and marked turn/session coverage both before and after prompt assembly.
`complete_rate` is the proportion of measured rows that cover every marked turn
or answer session for the indicated stage. `measured` excludes rows without the
stage field or the matching annotation. These labels describe the local
exploratory classification, which used reference answers and evidence.

The scorer verifies the SHA-256 of [unified_judge.py](unified_judge.py)
against the value in [protocol.py](protocol.py). This distribution replaces
the two absolute source paths in the provenance metadata with relative paths.
The unified-v1 prompts and parser are unchanged. The method name is
not passed to the judge. It reports accuracy only for actual graded predictions,
counts prepared/answered/graded separately, and preserves abstention cases. A
prepared prompt has no accuracy. Paired wins compare common graded IDs and reject
different candidate hashes within a source. Annotation coverage, complete sufficient-set coverage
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
For the 2×2 experiment, candidate coverage is measured before trimming, retention
and answer coverage after trimming, and accuracy per selected question category.
Native-versus-archive contrasts estimate the effect of the captured candidate pools
under the shared replay protocol; they do not isolate a particular retrieval route.
Manually audit `_abs` answers and evidence separately before treating judge scores
as verified abstention behavior. Keep any human correction separate from the
unchanged unified-v1 scores and record its rationale.
