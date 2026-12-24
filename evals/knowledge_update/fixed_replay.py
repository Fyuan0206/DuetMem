"""Freeze the original turns that appeared in an archived answer context."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from duetmem import render
from duetmem.memory.models import Recall

from .protocol import (
    COGNITIVE_OPERATIONS, FINAL_TURN_SOURCE, QUESTION_TYPES, dataset_turns, evidence_from, file_hash,
    index_cognitive_labels, index_unique, parse_time, read_jsonl, seal_snapshot,
    serialize, snapshot_base, write_json, write_jsonl,
)


CANDIDATE_SOURCE = FINAL_TURN_SOURCE


def _original_context(evidence):
    return render(Recall(facts=(), policies=(), evidence=evidence, bundles=(), raw_evidence=evidence))


def _context_hash(context):
    return sha256(context.encode("utf-8")).hexdigest()


def freeze_final_turns(item, archived):
    """Verify an archived row and freeze the IDs in its final prompt order."""
    qid = item["question_id"]
    if any(archived[key] != item[key] for key in ("question_id", "question", "question_type")):
        raise ValueError(f"Archive question mismatch: {qid}")
    if archived["reference"] != item["answer"]:
        raise ValueError(f"Archive reference mismatch: {qid}")
    original, labels = dataset_turns(item)
    by_id = {entry.id: entry for entry in original}
    snapshot = snapshot_base(item, "day-end", CANDIDATE_SOURCE)
    cutoff = parse_time(snapshot["knowledge_cutoff"])
    trace = archived.get("recall_trace")
    if (not isinstance(trace, dict) or not isinstance(trace.get("asked_at"), str)
            or parse_time(trace["asked_at"]) != cutoff):
        raise ValueError(f"Archive trace does not match the day-end cutoff: {qid}")
    ids = trace.get("included_evidence_ids")
    count = archived.get("retrieved_count")
    if (not isinstance(ids, list) or any(not isinstance(identity, str) for identity in ids)
            or len(set(ids)) != len(ids) or type(count) is not int or count != len(ids)):
        raise ValueError(f"Invalid final evidence IDs or count: {qid}")
    for identity in ids:
        if identity not in by_id or by_id[identity].recorded_at > cutoff:
            raise ValueError(f"Final evidence is absent from the visible original turns: {identity}")
    archived_hash = archived.get("memory_sha256")
    if not isinstance(archived_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", archived_hash):
        raise ValueError(f"Missing or invalid archived memory fingerprint: {qid}")
    evidence = tuple(by_id[identity] for identity in ids)
    snapshot.update(
        candidates=[serialize(entry) for entry in evidence],
        archived_memory_sha256=archived_hash,
        evidence_block_sha256=_context_hash(_original_context(evidence)),
    )
    return seal_snapshot(snapshot), labels


def fixed_evidence(snapshot):
    """Return the frozen original-turn block with no selection or trimming."""
    if snapshot.get("candidate_source") != CANDIDATE_SOURCE:
        raise ValueError("Expected a fixed-final-original-turns snapshot")
    evidence = tuple(evidence_from(value) for value in snapshot["candidates"])
    context = _original_context(evidence)
    if _context_hash(context) != snapshot["evidence_block_sha256"]:
        raise ValueError(f"Fixed evidence block changed: {snapshot['question_id']}")
    return evidence, context


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True, help="Archived final-results.jsonl with recall_trace")
    parser.add_argument("--output", type=Path, required=True, help="New directory for inputs, labels and manifest")
    parser.add_argument("--question-type", action="append", choices=QUESTION_TYPES)
    parser.add_argument("--cognitive-labels", type=Path, help="Offline cognitive classification JSONL")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--question-ids", type=Path, help="JSON array of explicit question IDs")
    selection.add_argument("--answer-mode", choices=(
        "arithmetic", "integrate", "integration_compute", "personalize", "recall",
        "temporal", "temporal_compute", "time_lookup",
    ))
    selection.add_argument("--operation", choices=sorted(COGNITIVE_OPERATIONS))
    args = parser.parse_args(argv)
    if bool(args.operation) != bool(args.cognitive_labels):
        parser.error("--operation and --cognitive-labels must be used together")

    dataset = index_unique(json.loads(args.dataset.read_bytes()))
    archived = index_unique(read_jsonl(args.archive))
    if dataset.keys() != archived.keys():
        raise ValueError("Archive and dataset must contain the same question IDs")
    cohort = [row for row in dataset.values() if not args.question_type or row["question_type"] in args.question_type]
    if args.question_ids:
        ids = json.loads(args.question_ids.read_bytes())
        if not isinstance(ids, list) or any(not isinstance(qid, str) for qid in ids) or len(ids) != len(set(ids)):
            raise ValueError("--question-ids must be a JSON array of unique question IDs")
        wanted = set(ids)
        missing = wanted - {row["question_id"] for row in cohort}
        if missing:
            raise ValueError(f"Question IDs missing from the selected categories: {sorted(missing)}")
        cohort = [row for row in cohort if row["question_id"] in wanted]
    if args.answer_mode:
        cohort = [row for row in cohort if archived[row["question_id"]]["answer_mode"] == args.answer_mode]
    if args.operation:
        cognitive = index_cognitive_labels(read_jsonl(args.cognitive_labels))
        for row in cohort:
            label = cognitive.get(row["question_id"])
            if (label is None or any(label[key] != row[key] for key in ("question", "question_type"))
                    or label["is_abstention"] != row["question_id"].endswith("_abs")):
                raise ValueError(f"Cognitive label missing or mismatched: {row['question_id']}")
        cohort = [row for row in cohort if args.operation in cognitive[row["question_id"]]["operations"]]
    if not cohort:
        raise ValueError("No questions match the requested selection")

    pairs = [freeze_final_turns(row, archived[row["question_id"]]) for row in cohort]
    args.output.mkdir(parents=True)
    inputs = args.output / "inputs.jsonl"
    labels = args.output / "labels.jsonl"
    write_jsonl(inputs, [snapshot for snapshot, _ in pairs])
    write_jsonl(labels, [label for _, label in pairs])
    write_json(args.output / "manifest.json", {
        "stage": "freeze", "candidate_source": CANDIDATE_SOURCE, "visibility": "day-end",
        "scope": "Reconstructed original turns from archived final trace; differs from the full historic render.",
        "dataset_sha256": file_hash(args.dataset), "archive_sha256": file_hash(args.archive),
        "cognitive_labels_sha256": file_hash(args.cognitive_labels) if args.cognitive_labels else None,
        "inputs_sha256": file_hash(inputs), "labels_sha256": file_hash(labels),
        "question_ids": [row["question_id"] for row in cohort], "questions": len(cohort),
        "question_types": args.question_type, "archived_answer_mode": args.answer_mode,
        "cognitive_operation": args.operation,
    })
    print(f"Frozen {len(cohort)} fixed original-turn contexts in {args.output}")


if __name__ == "__main__":
    main()
