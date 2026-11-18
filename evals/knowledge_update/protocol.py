"""Archive replay, serialization and label-only metrics."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import re

from duetmem import Evidence, FactVersion, FactWrite


WORKSPACE = next((parent for parent in Path(__file__).resolve().parents if (parent / "实验").is_dir()), None)
DATASET = (WORKSPACE / "实验/datasets/LongMemEval-S/longmemeval_s.json" if WORKSPACE
           else Path("data/longmemeval_s.json"))
ARCHIVE = (WORKSPACE / "实验/results/RAW-RAG/longmemeval/qwen9b-20261116/final-results.jsonl" if WORKSPACE
           else Path("data/raw-rag-results.jsonl"))
JUDGE = Path(__file__).with_name("unified_judge.py")
JUDGE_SHA = "57f16ac0ba97d1041d00fd73de3d48265f1305eea6de353394fa00ed1441be3d"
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


def serialize(item):
    value = asdict(item)
    for key, entry in value.items():
        if isinstance(entry, datetime):
            value[key] = entry.isoformat()
    return value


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


def freeze_question(item, archived):
    """Expand ranked archived windows into unique turns; do not copy labels."""
    qid = item["question_id"]
    index_unique([item])
    if archived["question_id"] != qid or archived["question"] != item["question"]:
        raise ValueError(f"Archive question mismatch: {qid}")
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
    selected, seen, windows = [], set(), []
    cutoff = parse_time(item["question_date"])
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
    snapshot = {
        "question_id": qid, "base_question_id": qid, "variant_id": "original",
        "question": item["question"], "as_of": cutoff.isoformat(),
        "knowledge_cutoff": cutoff.isoformat(), "candidates": selected,
        "windows": windows, "expansion": "exclusive_end_unique_turns_rank_order",
        "scope": "answer-relevant-session-subset; original-question replay",
    }
    snapshot["candidate_hash"] = fingerprint(snapshot)
    # The answer path gets only snapshot. These fields are scoring-only.
    labels = {
        "question_id": qid, "question_type": item["question_type"],
        "reference": item["answer"], "is_abstention": qid.endswith("_abs"),
        "answer_session_ids": item.get("answer_session_ids", []),
        "answer_marked_evidence_ids": annotated,
    }
    return snapshot, labels


def load_archive(dataset=DATASET, archive=ARCHIVE, expected=78):
    items = json.loads(Path(dataset).read_text(encoding="utf-8"))
    index_unique(items)
    questions = [row for row in items if row["question_type"] == "knowledge-update"]
    if len(questions) != expected:
        raise ValueError(f"Expected {expected} knowledge-update questions; found {len(questions)}")
    archived = index_unique(read_jsonl(archive))
    return [freeze_question(item, archived[item["question_id"]]) for item in questions]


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


def metrics(rows, labels):
    labels = index_unique(labels)
    seen = set()
    hashes = {}
    answer_protocols = set()
    judge_protocols = set()
    shared_extractions = set()
    by_arm = {}
    for row in rows:
        if row.get("correct") is not None and (type(row["correct"]) is not int or row["correct"] not in (0, 1)):
            raise ValueError("Judgements must be integer 0/1 or absent")
        key = row["arm"], row["question_id"]
        if key in seen:
            raise ValueError(f"Duplicate result: {key}")
        seen.add(key)
        candidate_hash = row.get("candidate_hash")
        if candidate_hash and hashes.setdefault(row["question_id"], candidate_hash) != candidate_hash:
            raise ValueError("Cannot compare arms with different frozen candidate hashes")
        if row.get("answer_protocol_hash"):
            answer_protocols.add(row["answer_protocol_hash"])
        if row.get("judge_protocol_hash"):
            judge_protocols.add(row["judge_protocol_hash"])
        if row["arm"] in {"latest", "duetmem"} and row.get("claims_hash"):
            shared_extractions.add(row["claims_hash"])
        by_arm.setdefault(row["arm"], []).append(row)
    if len(answer_protocols) > 1 or len(judge_protocols) > 1 or len(shared_extractions) > 1:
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
    paired = {}
    for left, right in (("raw", "latest"), ("raw", "duetmem"), ("latest", "duetmem")):
        a = {r["question_id"]: r for r in by_arm.get(left, ()) if type(r.get("correct")) is int}
        b = {r["question_id"]: r for r in by_arm.get(right, ()) if type(r.get("correct")) is int}
        common = a.keys() & b.keys()
        paired[f"{left}_vs_{right}"] = {
            "paired": len(common),
            "left_only_correct": sum(a[q]["correct"] == 1 and b[q]["correct"] == 0 for q in common),
            "right_only_correct": sum(a[q]["correct"] == 0 and b[q]["correct"] == 1 for q in common),
        }
    return {"arms": summary, "paired": paired, "scope": "original knowledge-update replay; not historical RAW-RAG score"}
