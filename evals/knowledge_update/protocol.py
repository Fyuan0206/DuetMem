"""Archive replay, serialization and label-only metrics."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from itertools import combinations
import re

from duetmem import Evidence, FactVersion, FactWrite


WORKSPACE = next((parent for parent in Path(__file__).resolve().parents if (parent / "实验").is_dir()), None)
DATASET = (WORKSPACE / "实验/datasets/LongMemEval-S/longmemeval_s.json" if WORKSPACE
           else Path("data/longmemeval_s.json"))
ARCHIVE = (WORKSPACE / "实验/results/RAW-RAG/longmemeval/qwen9b-20261116/final-results.jsonl" if WORKSPACE
           else Path("data/raw-rag-results.jsonl"))
JUDGE = Path(__file__).with_name("unified_judge.py")
JUDGE_SHA = "57f16ac0ba97d1041d00fd73de3d48265f1305eea6de353394fa00ed1441be3d"
FINAL_TURN_SOURCE = "archived_final_original_turns"
RAW_SOURCE = (
    "https://github.com/Litmeb/RAW-RAG/blob/"
    "95639191e9547219b426710e50fe1a36235e26fc/"
    "methods/EverCore/evaluation/src/adapters/rag_adapter.py"
)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def fingerprint(value):
    return sha256(json_text(value).encode("utf-8")).hexdigest()


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json_text(value) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path, values):
    Path(path).write_text("".join(json_text(value) + "\n" for value in values), encoding="utf-8")


def parse_time(value):
    if isinstance(value, datetime):
        result = value
    else:
        try:
            result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            result = datetime.strptime(value, "%Y/%m/%d (%a) %H:%M")
    # Dataset dates are UTC, matching the archived Hindsight loader convention.
    return result.replace(tzinfo=timezone.utc) if result.tzinfo is None else result


def json_ready(value):
    """Serialize traces/plans explicitly; never stringify arbitrary objects."""
    if is_dataclass(value):
        return json_ready(asdict(value))
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("JSON object keys must be strings")
        return {key: json_ready(entry) for key, entry in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_ready(entry) for entry in value]
    if value is None or type(value) in {str, int, float, bool}:
        return value
    raise TypeError(f"Unsupported JSON value: {type(value).__name__}")


def serialize(item):
    return json_ready(item)


def evidence_from(value):
    fields = dict(value)
    fields["recorded_at"] = parse_time(fields["recorded_at"])
    if fields.get("occurred_at"):
        fields["occurred_at"] = parse_time(fields["occurred_at"])
    return Evidence(**fields)


def fact_from(value):
    fields = dict(value)
    fields["valid_from"] = parse_time(fields["valid_from"])
    cls = FactWrite
    if "valid_to" in fields:
        cls = FactVersion
        if fields["valid_to"]:
            fields["valid_to"] = parse_time(fields["valid_to"])
    return cls(**fields)


def index_unique(rows, key="question_id"):
    result = {}
    for row in rows:
        identity = row[key]
        if not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", identity):
            raise ValueError(f"Unsafe {key}; use ASCII letters, digits, underscore or hyphen")
        if identity in result:
            raise ValueError(f"Duplicate {key}: {identity}")
        result[identity] = row
    return result


QUESTION_TYPES = (
    "knowledge-update", "temporal-reasoning", "multi-session",
    "single-session-user", "single-session-assistant", "single-session-preference",
)

COGNITIVE_PRIMARY = frozenset({
    "event", "interaction", "personal_fact", "preference", "knowledge", "procedure", "intention",
})
COGNITIVE_OPERATIONS = frozenset({
    "recall", "time_anchor", "time_order", "time_interval", "version_select", "integrate",
    "aggregate", "quantity_compute", "personalize",
})


def index_cognitive_labels(rows):
    """Validate the report-side projection of the cognitive classification JSONL."""
    for row in rows:
        if not isinstance(row, dict) or "question_id" not in row:
            raise ValueError("Cognitive labels require a question_id object field")
        primary, ops, qid = row.get("primary"), row.get("operations"), row["question_id"]
        if not isinstance(primary, str) or primary not in COGNITIVE_PRIMARY:
            raise ValueError(f"Unknown primary cognitive category: {qid}")
        if (not isinstance(ops, list) or not ops
                or any(not isinstance(op, str) or op not in COGNITIVE_OPERATIONS for op in ops)
                or len(ops) != len(set(ops)) or ("recall" in ops and len(ops) != 1)):
            raise ValueError(f"Invalid cognitive operations: {qid}")
        if (row.get("question_type") not in QUESTION_TYPES
                or not isinstance(row.get("question"), str) or not row["question"].strip()
                or type(row.get("is_abstention")) is not bool
                or type(row.get("needs_review")) is not bool):
            raise ValueError(f"Invalid cognitive label metadata: {qid}")
    return index_unique(rows)


def dataset_turns(item):
    """Sanitize original messages while keeping answer annotations separate."""
    qid = item["question_id"]
    index_unique([item])
    dates, ids, sessions = (item[k] for k in ("haystack_dates", "haystack_session_ids", "haystack_sessions"))
    if not len(dates) == len(ids) == len(sessions) or len(ids) != len(set(ids)):
        raise ValueError(f"Invalid session alignment: {qid}")
    turns, annotated = [], []
    for date, session_id, messages in zip(dates, ids, sessions):
        for position, message in enumerate(messages):
            entry = Evidence(f"{qid}:{session_id}:{position}", session_id, str(position),
                             message["role"], message["content"], parse_time(date))
            turns.append(entry)
            if message.get("has_answer") is True:
                annotated.append(entry.id)
    labels = {
        "question_id": qid, "question_type": item["question_type"],
        "reference": item["answer"], "is_abstention": qid.endswith("_abs"),
        "answer_session_ids": item.get("answer_session_ids", []),
        "answer_marked_evidence_ids": annotated,
    }
    return turns, labels


def snapshot_base(item, visibility, source):
    if visibility not in {"exact", "day-end"}:
        raise ValueError("visibility must be exact or day-end")
    asked = parse_time(item["question_date"])
    cutoff = asked if visibility == "exact" else asked.replace(hour=23, minute=59, second=59, microsecond=999999)
    return {
        "question_id": item["question_id"], "base_question_id": item["question_id"],
        "variant_id": "original", "question": item["question"], "asked_at": asked.isoformat(),
        "as_of": cutoff.isoformat(), "knowledge_cutoff": cutoff.isoformat(),
        "visibility": visibility, "candidate_source": source,
        "scope": "answer-relevant-session-subset; original-question replay",
    }


def seal_snapshot(snapshot):
    snapshot["query_hash"] = fingerprint({key: snapshot[key] for key in (
        "question_id", "question", "asked_at", "as_of", "knowledge_cutoff", "visibility"
    )})
    snapshot["candidate_hash"] = fingerprint(snapshot)
    return snapshot


def freeze_question(item, archived, *, visibility="exact"):
    """Expand ranked archived windows into unique turns; do not copy labels."""
    qid = item["question_id"]
    if archived["question_id"] != qid or archived["question"] != item["question"]:
        raise ValueError(f"Archive question mismatch: {qid}")
    turns, labels = dataset_turns(item)
    snapshot = snapshot_base(item, visibility, "raw_archive")
    selected, seen, windows = [], set(), []
    cutoff = parse_time(snapshot["knowledge_cutoff"])
    for window in archived["retrieved"]:
        start, end = window["start_turn"], window["end_turn"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(turns):
            raise ValueError(f"Invalid exclusive turn range in {qid}: {start}, {end}")
        windows.append({key: window[key] for key in (
            "chunk_id", "start_turn", "end_turn", "embedding_rank", "rerank_rank"
        ) if key in window})
        # Pinned upstream _annotate_token_chunks_with_turns uses [start, end).
        for turn in turns[start:end]:
            if turn.recorded_at <= cutoff and turn.id not in seen:
                seen.add(turn.id)
                selected.append(serialize(turn))
    snapshot.update(candidates=selected, windows=windows, expansion="exclusive_end_unique_turns_rank_order")
    return seal_snapshot(snapshot), labels


def freeze_native(item, native, *, visibility="exact"):
    """Import caller-exported ranked Evidence, verifying each original turn."""
    if native["question_id"] != item["question_id"] or native["question"] != item["question"]:
        raise ValueError("Native snapshot question differs from the dataset")
    original, labels = dataset_turns(item)
    originals = {turn.id: turn for turn in original}
    snapshot = snapshot_base(item, visibility, "native")
    for key in ("as_of", "knowledge_cutoff"):
        if key in native and parse_time(native[key]) != parse_time(snapshot[key]):
            raise ValueError(f"Native {key} differs from the selected visibility contract")
    if not isinstance(native.get("candidates"), list):
        raise ValueError("Native snapshot must contain a ranked candidates list")
    selected = {}
    cutoff = parse_time(snapshot["knowledge_cutoff"])
    for value in native["candidates"]:
        turn = evidence_from(value)
        if originals.get(turn.id) != turn:
            raise ValueError(f"Native evidence differs from original message: {turn.id}")
        if turn.recorded_at > cutoff:
            raise ValueError(f"Native evidence is unavailable at the requested cutoff: {turn.id}")
        selected.setdefault(turn.id, serialize(turn))
    snapshot.update(candidates=list(selected.values()), expansion="native_ranked_original_turns",
                    native_record_hash=fingerprint(native))
    trace = native.get("trace")
    if trace is not None and not isinstance(trace, dict):
        raise ValueError("Native trace must be an object")
    anchors = (trace or {}).get("anchors")
    if anchors:
        if not isinstance(anchors, list) or len(anchors) != 2:
            raise ValueError("Native anchor trace must contain two groups")
        groups = []
        for anchor in anchors:
            if not isinstance(anchor, dict) or not isinstance(anchor.get("merged_ids"), list):
                raise ValueError("Native anchors require their merged ranked IDs")
            ids = anchor["merged_ids"]
            if any(not isinstance(source, str) or source not in selected for source in ids):
                raise ValueError("Native anchor refers to evidence outside the frozen pool")
            groups.append(list(dict.fromkeys(ids)))
        snapshot["anchor_groups"] = groups
    return seal_snapshot(snapshot), labels


def load_archive(dataset=DATASET, archive=ARCHIVE, expected=78, *,
                 question_types=("knowledge-update",), question_ids=None,
                 native_candidates=None, visibility="exact"):
    items = json.loads(Path(dataset).read_text(encoding="utf-8"))
    index_unique(items)
    if not question_types or set(question_types) - set(QUESTION_TYPES):
        raise ValueError("Unknown or empty question-type selection")
    questions = [row for row in items if row["question_type"] in question_types]
    if question_ids is not None:
        wanted = set(question_ids)
        if not wanted or len(wanted) != len(question_ids):
            raise ValueError("Question-ID selection must be nonempty and unique")
        missing = wanted - {row["question_id"] for row in questions}
        if missing:
            raise ValueError(f"Question IDs missing from the selected categories: {sorted(missing)}")
        questions = [row for row in questions if row["question_id"] in wanted]
    if not questions or (expected is not None and len(questions) != expected):
        raise ValueError(f"Expected {expected} selected questions; found {len(questions)}")
    source = index_unique(read_jsonl(native_candidates or archive))
    build = freeze_native if native_candidates else freeze_question
    return [build(item, source[item["question_id"]], visibility=visibility) for item in questions]


def coverage(ids, labels):
    """Annotation coverage is diagnostic, not a sufficient-evidence proof."""
    expected = set(labels.get("answer_marked_evidence_ids", ()))
    return len(set(ids) & expected) / len(expected) if expected else None


def sufficient(ids, labels):
    groups = labels.get("sufficient_evidence_sets")
    if not groups or labels.get("is_abstention"):
        return None
    if any(not group for group in groups):
        raise ValueError("Sufficient-evidence sets must be nonempty")
    return any(set(group) <= set(ids) for group in groups)


def cognitive_group_metrics(group, labels, cognitive):
    graded = [row["correct"] for row in group if type(row.get("correct")) is int]
    evidence = {}
    for stage in ("candidate", "included"):
        for unit, key in (("evidence", "answer_marked_evidence_ids"), ("session", "answer_session_ids")):
            field = f"{stage}_{unit}_ids"
            measured = []
            for row in group:
                expected = set(labels[row["question_id"]].get(key, ()))
                if expected and field in row:
                    measured.append(len(expected.intersection(row[field])) / len(expected))
            evidence[f"{stage}_{'turns' if unit == 'evidence' else 'sessions'}"] = {
                "measured": len(measured),
                "mean_coverage": sum(measured) / len(measured) if measured else None,
                "complete_rate": measured.count(1.0) / len(measured) if measured else None,
            }
    return {
        "prepared": len(group), "graded": len(graded), "correct": sum(graded),
        "accuracy": sum(graded) / len(graded) if graded else None,
        "abstention_questions": sum(cognitive[row["question_id"]]["is_abstention"] for row in group),
        "needs_review": sum(cognitive[row["question_id"]]["needs_review"] for row in group),
        "annotated_evidence": evidence,
    }


def metrics(rows, labels, *, cognitive_labels=None):
    labels = index_unique(labels)
    cognitive = index_cognitive_labels(cognitive_labels) if cognitive_labels is not None else None
    seen = set()
    hashes = {}
    answer_protocols = set()
    fixed_protocols = {}
    fixed_controls = set()
    fixed_contexts = {}
    judge_protocols = set()
    shared_extractions = {}
    queries, plans = {}, {}
    by_arm = {}
    for row in rows:
        if cognitive is not None:
            qid = row["question_id"]
            label = cognitive.get(qid)
            if label is None:
                raise ValueError(f"Missing cognitive label for result: {qid}")
            if (label["question_type"] != labels[qid]["question_type"]
                    or label["is_abstention"] != labels[qid].get("is_abstention", False)
                    or ("question" in row and label["question"] != row["question"])):
                raise ValueError(f"Cognitive label metadata differs from the replay: {qid}")
        if row.get("correct") is not None and (type(row["correct"]) is not int or row["correct"] not in (0, 1)):
            raise ValueError("Judgements must be integer 0/1 or absent")
        source = row.get("candidate_source", "legacy")
        if source not in {"legacy", "raw_archive", "native", FINAL_TURN_SOURCE}:
            raise ValueError(f"Unknown candidate source: {source}")
        if source != "legacy" and any(not row.get(field) for field in (
            "candidate_hash", "query_hash", "selection_plan_hash", "answer_protocol_hash"
        )):
            raise ValueError("Source-aware comparison requires candidate, query, plan and answer protocol hashes")
        cell = row["arm"] if source == "legacy" else f"{source}/{row['arm']}"
        if source == FINAL_TURN_SOURCE:
            policy = row.get("answer_policy")
            context = row.get("evidence_context_sha256")
            controls = row.get("answer_controls_hash")
            if row["arm"] != "raw" or policy not in {"legacy", "grounded", "verified"} or not context or not controls:
                raise ValueError("Final-turn comparisons require the evidence and answer controls of a raw policy run")
            if fixed_contexts.setdefault(row["question_id"], context) != context:
                raise ValueError("Cannot compare policies with different rendered evidence for a question")
            cell += f"/{policy}"
            protocol = row["answer_protocol_hash"]
            if fixed_protocols.setdefault(cell, protocol) != protocol:
                raise ValueError("Cannot mix different answer protocols within one policy")
            fixed_controls.add(controls)
        key = cell, row["question_id"]
        if key in seen:
            raise ValueError(f"Duplicate result: {key}")
        seen.add(key)
        candidate_hash = row.get("candidate_hash")
        if candidate_hash and hashes.setdefault((source, row["question_id"]), candidate_hash) != candidate_hash:
            raise ValueError("Cannot compare same-source arms with different frozen candidate hashes")
        for field, seen_values in (("query_hash", queries), ("selection_plan_hash", plans)):
            value = row.get(field)
            if value and seen_values.setdefault(row["question_id"], value) != value:
                raise ValueError(f"Cannot compare different {field} values for the same question")
        if source != FINAL_TURN_SOURCE and row.get("answer_protocol_hash"):
            answer_protocols.add(row["answer_protocol_hash"])
        if row.get("judge_protocol_hash"):
            judge_protocols.add(row["judge_protocol_hash"])
        if row["arm"] in {"latest", "duetmem"} and row.get("claims_hash"):
            shared_extractions.setdefault(source, set()).add(row["claims_hash"])
        by_arm.setdefault(cell, []).append(row)
    if fixed_protocols and len(fixed_protocols) != len(by_arm):
        raise ValueError("Final-turn policy comparisons use their own frozen evidence cohort")
    if (len(answer_protocols) > 1 or len(fixed_controls) > 1 or len(judge_protocols) > 1
            or any(len(values) > 1 for values in shared_extractions.values())):
        raise ValueError("Cannot compare arms with different answering, scoring, or extraction inputs")
    summary = {}
    for arm, group in by_arm.items():
        answered = [row for row in group if row.get("prediction") is not None]
        graded = [row for row in group if type(row.get("correct")) is int]
        positive = [row for row in graded if labels[row["question_id"]].get("is_abstention")]
        answerable = [row for row in answered if not labels[row["question_id"]].get("is_abstention")]
        input_tokens = [row["input_tokens"] for row in group if row.get("input_tokens") is not None]
        def mean(values):
            values = [value for value in values if value is not None]
            return sum(values) / len(values) if values else None
        summary[arm] = {
            "prepared": len(group), "answered": len(answered), "graded": len(graded),
            "correct": sum(row["correct"] for row in graded),
            "accuracy": mean([row["correct"] for row in graded]),
            "correct_abstention_rate": mean([row["correct"] for row in positive]),
            "answerable_abstention_rate": mean([row.get("abstain") for row in answerable]),
            "mean_annotated_turn_coverage": mean([coverage(row["included_evidence_ids"], labels[row["question_id"]]) for row in group]),
            "candidate_annotated_turn_coverage": mean([
                coverage(row["candidate_evidence_ids"], labels[row["question_id"]])
                for row in group if "candidate_evidence_ids" in row
            ]),
            "candidate_sufficient_evidence_rate": mean([
                sufficient(row["candidate_evidence_ids"], labels[row["question_id"]])
                for row in group if "candidate_evidence_ids" in row
            ]),
            "mean_candidate_turn_retention": mean([
                len(set(row["included_evidence_ids"])) / len(set(row["candidate_evidence_ids"]))
                for row in group if row.get("candidate_evidence_ids")
            ]),
            "unsupported_rate": mean([row.get("unsupported_fired") for row in group]),
            "mean_bundle_count": mean([row.get("bundle_count") for row in group]),
            "answer_session_hit_rate": mean([
                bool(set(row.get("included_session_ids", ())) & set(labels[row["question_id"]]["answer_session_ids"]))
                for row in group if labels[row["question_id"]].get("answer_session_ids")
            ]),
            "sufficient_evidence_rate": mean([sufficient(row["included_evidence_ids"], labels[row["question_id"]]) for row in group]),
            "sufficient_citation_rate": mean([sufficient(row.get("cited_evidence_ids", ()), labels[row["question_id"]]) for row in answered]),
            "mean_input_tokens": mean(input_tokens),
            "median_input_tokens": median(input_tokens) if input_tokens else None,
            "all_answers_graded": bool(answered) and len(answered) == len(graded),
        }
        summary[arm]["by_question_type"] = {}
        verified = [row for row in group if row.get("verification_status")]
        if verified:
            summary[arm]["verification_status_counts"] = dict(Counter(row["verification_status"] for row in verified))
            summary[arm]["answer_path_counts"] = dict(Counter(row["answer_path"] for row in verified if "answer_path" in row))
            summary[arm]["fallback_rate"] = mean([
                row["answer_path"] == "evidence_fallback" for row in verified if "answer_path" in row
            ])
        for category in sorted({labels[row["question_id"]]["question_type"] for row in group}):
            selected = [row for row in group if labels[row["question_id"]]["question_type"] == category]
            category_grades = [row["correct"] for row in selected if type(row.get("correct")) is int]
            summary[arm]["by_question_type"][category] = {
                "prepared": len(selected), "graded": len(category_grades),
                "correct": sum(category_grades), "accuracy": mean(category_grades),
            }
        if cognitive is not None:
            by_primary, by_operation = {}, {}
            for row in group:
                label = cognitive[row["question_id"]]
                by_primary.setdefault(label["primary"], []).append(row)
                for operation in label["operations"]:
                    by_operation.setdefault(operation, []).append(row)
            for key, groups in (("by_cognitive_primary", by_primary), ("by_cognitive_operation", by_operation)):
                summary[arm][key] = {
                    name: cognitive_group_metrics(selected, labels, cognitive) for name, selected in groups.items()
                }
    paired = {}
    for left, right in combinations(sorted(by_arm), 2):
        left_source, left_arm = left.split("/", 1) if "/" in left else ("legacy", left)
        right_source, right_arm = right.split("/", 1) if "/" in right else ("legacy", right)
        if left_source != right_source and left_arm != right_arm:
            continue  # Diagonal contrasts change both factors and do not isolate either.
        a = {r["question_id"]: r for r in by_arm.get(left, ()) if type(r.get("correct")) is int}
        b = {r["question_id"]: r for r in by_arm.get(right, ()) if type(r.get("correct")) is int}
        common = a.keys() & b.keys()
        paired[f"{left}_vs_{right}"] = {
            "contrast": "answer_policy" if fixed_protocols else (
                "representation" if left_source == right_source else "candidate_source"
            ),
            "paired": len(common),
            "left_only_correct": sum(a[q]["correct"] == 1 and b[q]["correct"] == 0 for q in common),
            "right_only_correct": sum(a[q]["correct"] == 0 and b[q]["correct"] == 1 for q in common),
        }
    return {"arms": summary, "paired": paired,
            "scope": "frozen-evidence replay; report selected cohorts separately from historical native scores"}
