"""Reuse diagnosed memory banks without calling an extraction or answer model."""

import argparse
from dataclasses import asdict, is_dataclass
from datetime import datetime
import json
import os
from pathlib import Path
from uuid import uuid4

from duetmem import DuetMem, PostgresStore, render
from .protocol import (
    DATASET, evidence_from, index_unique, json_text, parse_time, read_jsonl,
    serialize, snapshot_base,
)
from .runner import load_inputs


def _store(variable):
    dsn = os.environ.get(variable)
    if not dsn:
        raise ValueError(f"Set {variable} before opening an evaluation database")
    return PostgresStore(dsn)


def _plain(value):
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def _models(args):
    if args.embedder is None and args.reranker is None:
        return {}
    if not all(path is not None and path.is_dir() for path in (args.embedder, args.reranker)):
        raise ValueError("Provide both local --embedder and --reranker directories")
    from sentence_transformers import CrossEncoder, SentenceTransformer

    embedder = SentenceTransformer(str(args.embedder.resolve()), device="cpu", local_files_only=True)
    reranker = CrossEncoder(str(args.reranker.resolve()), device="cpu", local_files_only=True)
    return {
        "embed": lambda text: embedder.encode(text, normalize_embeddings=True).tolist(),
        "rerank": lambda query, texts: reranker.predict([(query, text) for text in texts]).tolist(),
    }


def capture(args):
    items = index_unique(json.loads(args.dataset.read_text(encoding="utf-8")))
    existing = index_unique(read_jsonl(args.existing_results))
    store = _store("DUETMEM_SOURCE_DSN")
    models = _models(args)
    for qid in args.question_id:
        item, saved = items[qid], existing[qid]
        if item["question"] != saved["question"]:
            raise ValueError(f"Dataset question differs from the recorded run: {qid}")
        base = snapshot_base(item, args.visibility, "native")
        trace = {}
        recalled = DuetMem(store, **models).recall(
            saved["bank_id"], item["question"],
            asked_at=parse_time(base["knowledge_cutoff"]),
            evidence_limit=args.evidence_limit, policy_limit=0,
            token_budget=args.trace_budget, trace=trace,
        )
        candidates = trace.pop("candidates")
        yield {
            "question_id": qid, "question": item["question"],
            "as_of": base["as_of"], "knowledge_cutoff": base["knowledge_cutoff"],
            "candidates": [serialize(item) for item in candidates],
            "retrieval_profile": "local_vector_and_rerank" if models else "keyword",
            "requested_evidence_limit": args.evidence_limit,
            "trace": _plain(trace), "rendered_context": render(recalled),
        }


def project_snapshot(source, replay, source_bank, snapshot):
    """Apply only observations supported by this frozen evidence pool."""
    cutoff = parse_time(snapshot["knowledge_cutoff"])
    candidates = [evidence_from(record) for record in snapshot["candidates"]]
    expected = {item.id: item for item in candidates}
    if any(item.recorded_at > cutoff for item in candidates):
        raise ValueError("Frozen candidates contain evidence after the cutoff")
    with source.read_snapshot() as reader:
        original = {item.id: item for item in reader.get_evidence(source_bank, list(expected))}
        if original != expected:
            raise ValueError("Frozen evidence differs from the original bank")
        eligible = [item for item in reader.observations(source_bank)
                    if set(item.claim.evidence_ids) <= expected.keys()]

    bank = f"duetmem-v02-replay-{uuid4().hex}"
    memory = DuetMem(replay)
    memory.retain(bank, evidence=candidates)
    for observation in eligible:
        memory.observe(bank, observation)
    return {
        "question_id": snapshot["question_id"], "candidate_hash": snapshot["candidate_hash"],
        "candidate_source": snapshot.get("candidate_source", "legacy"),
        "claims": [serialize(item.claim) for item in eligible],
        "versions": [serialize(item) for item in replay.fact_versions(bank)],
        "projection": "replayed_candidate_closed_observations", "refused_count": 0,
    }


def project(args):
    existing = index_unique(read_jsonl(args.existing_results))
    source = _store("DUETMEM_SOURCE_DSN")
    replay = _store("DUETMEM_REPLAY_DSN")
    replay.initialize()
    for snapshot in load_inputs(args.inputs):
        saved = existing[snapshot["question_id"]]
        if snapshot["question"] != saved["question"]:
            raise ValueError("Frozen question differs from the recorded run")
        yield project_snapshot(source, replay, saved["bank_id"], snapshot)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    reader = sub.add_parser("capture", help="Read original candidates and diagnostics from existing banks")
    reader.add_argument("--dataset", type=Path, default=DATASET)
    reader.add_argument("--question-id", action="append", required=True)
    reader.add_argument("--visibility", choices=("exact", "day-end"), default="day-end")
    reader.add_argument("--evidence-limit", type=int, default=16)
    reader.add_argument("--trace-budget", type=int, default=24000)
    reader.add_argument("--embedder", type=Path)
    reader.add_argument("--reranker", type=Path)
    writer = sub.add_parser("project", help="Replay candidate-closed observations into scratch banks")
    writer.add_argument("--inputs", type=Path, required=True)
    for command in (reader, writer):
        command.add_argument("--existing-results", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists; select a new JSONL path")
    if args.command == "capture" and len(set(args.question_id)) != len(args.question_id):
        parser.error("Repeated question ID")
    rows = list((capture if args.command == "capture" else project)(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json_text(row) + "\n")
    print(f"Saved {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
