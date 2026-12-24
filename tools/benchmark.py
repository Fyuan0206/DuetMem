"""Build DuetMem banks, evaluate them read-only, or replay frozen contexts."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
import json
import os
from pathlib import Path
from statistics import mean
from uuid import uuid4

from psycopg.conninfo import conninfo_to_dict, make_conninfo

import duetmem
from duetmem import providers
from evals.knowledge_update import native_retry, runner
from evals.knowledge_update.protocol import (
    JUDGE_SHA, QUESTION_TYPES, dataset_turns, file_hash, fingerprint, index_unique,
    json_text, parse_time, read_jsonl, write_json, write_jsonl,
)
from tools import cohort, grounding, ku_fixed_replay, run_locomo
from tools.model_client import ModelClient


@dataclass
class Group:
    key: str
    sessions: list[list[duetmem.Evidence]]
    questions: list[dict]


def longmemeval(path):
    """One bank per question. Only role, text, time and turn IDs enter storage."""
    items = index_unique(json.loads(path.read_bytes()))
    for qid, item in items.items():
        if item["question_type"] not in QUESTION_TYPES or not item["question"].strip():
            raise ValueError(f"Invalid question or type for {qid}")
        asked = parse_time(item["question_date"])
        turns, _ = dataset_turns(item)
        sessions = [list(group) for _, group in groupby(turns, key=lambda turn: turn.session_id)]
        if not sessions or len(sessions) != len(item["haystack_sessions"]):
            raise ValueError(f"Empty history or session for {qid}")
        sessions.sort(key=lambda session: session[0].recorded_at)
        if sessions[-1][0].recorded_at.date() > asked.date():
            raise ValueError(f"History extends past the question day for {qid}")
        yield qid, sessions, [item]


def load_groups(args):
    load = longmemeval if args.dataset == "longmemeval" else run_locomo.load
    groups = [Group(*row) for row in load(args.data)]
    questions = index_unique(q for group in groups for q in group.questions)
    ids = list(questions)
    if args.question_id:
        chosen = set(args.question_id)
        if chosen - questions.keys():
            raise ValueError("Unknown --question-id")
        ids = [qid for qid in ids if qid in chosen]
    selected = set(ids[:args.limit][args.shard::args.split])
    if not selected:
        raise ValueError("No questions selected")
    for group in groups:
        group.questions = [q for q in group.questions if q["question_id"] in selected]
    return [group for group in groups if group.questions]


def coverage(groups):
    categories = Counter(q["question_type"] for group in groups for q in group.questions)
    return {
        "banks": len(groups), "questions": sum(categories.values()), "by_category": dict(categories),
        "sessions": sum(len(group.sessions) for group in groups),
        "turns": sum(len(session) for group in groups for session in group.sessions),
    }


def check_bank(store, bank, group):
    expected = {turn.id: turn for session in group.sessions for turn in session}
    actual = {turn.id: turn for turn in store.get_evidence(bank, list(expected))}
    if expected != actual:
        raise ValueError(f"Bank is incomplete or mismatched for {group.key}")


def database(dsn, *, read_only):
    if read_only:
        options = conninfo_to_dict(dsn).get("options", "")
        dsn = make_conninfo(dsn, options=(options + " -c default_transaction_read_only=on").strip())
    store = duetmem.PostgresStore(dsn)
    if not read_only:
        store.initialize()
    return store


def build(groups, memory, store, client, output, manifest):
    """Save the random bank IDs before ingestion so a failed segment can be retried."""
    state = output / "building.json"
    if state.exists():
        banks = json.loads(state.read_bytes())
    else:
        banks = {group.key: "duetmem-" + uuid4().hex for group in groups}
        write_json(state, banks)
    for group in groups:
        bank = banks[group.key]
        for session in group.sessions:
            client.context = {"bank_id": bank, "phase": "build", "session_ids": [session[0].session_id]}
            memory.ingest(bank, session, max_chars=3000, attempts=2, include_procedures=True)
        check_bank(store, bank, group)
        print(group.key, "built", flush=True)
    write_json(output / "banks.json", {
        "dataset": manifest["dataset"], "dataset_sha256": manifest["dataset_sha256"],
        "build_sha256": fingerprint(manifest), "banks": banks,
    })


def read_banks(path, manifest, groups):
    index = json.loads((path / "banks.json").read_bytes())
    if any(index[key] != manifest[key] for key in ("dataset", "dataset_sha256")):
        raise ValueError("Bank index and dataset do not match")
    build_manifest = json.loads((path / "manifest.json").read_bytes())
    if (build_manifest["phase"] != "build" or index["build_sha256"] != fingerprint(build_manifest)
            or any(index[key] != build_manifest[key] for key in ("dataset", "dataset_sha256"))):
        raise ValueError("Bank index and build manifest do not match")
    if build_manifest["embedder"] != manifest["embedder"]:
        raise ValueError("Use the same embedding model for building and answering")
    banks = index["banks"]
    if len(set(banks.values())) != len(banks) or any(g.key not in banks for g in groups):
        raise ValueError("Missing or duplicate bank IDs")
    return banks


def predict(item, bank, memory, store, client, args, archived=None):
    fixed = ku_fixed_replay.frozen_recall(item, archived) if archived is not None else None
    locomo = args.dataset == "locomo"
    policy = archived.get("output_policy") if archived is not None else None
    # Do not expose references or annotated messages to prompt construction.
    request = {key: item[key] for key in ("question_id", "question", "question_date", "question_type")}
    request.update(answer="", haystack_session_ids=item["haystack_session_ids"],
                   haystack_sessions=[range(len(turns)) for turns in item["haystack_sessions"]])
    row = cohort.predict(
        request, bank, memory, store, client, client, duetmem, grounding, runner, native_retry,
        episodic_mode=args.episodic_mode, group_evidence=args.group_evidence,
        preserve_answer=args.preserve_answer or policy == "unmodified", fixed_recall=fixed,
        render_context=run_locomo.source_calendar if locomo else None,
        scoped_output=not locomo and (fixed is None or policy == cohort.SCOPED_OUTPUT_POLICY),
    )
    if fixed is not None:
        ku_fixed_replay.validate_replay(row, archived)
    if not isinstance(row["prediction"], str) or not row["prediction"].strip():
        raise ValueError(f"Empty prediction for {item['question_id']}")
    row.update(dataset=args.dataset, reference=item["answer"])
    return row


def evaluate(groups, banks, memory, store, client, output, args, archive=None):
    locomo = args.dataset == "locomo"
    judge = None if locomo else runner.load_judge()
    checkpoints = output / "answers"
    checkpoints.mkdir(exist_ok=True)
    rows = []
    for group in groups:
        if archive is None:
            check_bank(store, banks[group.key], group)
        for item in group.questions:
            qid = item["question_id"]
            archived = None if archive is None else archive[qid]
            bank = banks[group.key] if archived is None else archived["bank_id"]
            result = checkpoints / f"{qid}.json"
            pending = checkpoints / f"{qid}.prediction"
            if result.exists() or pending.exists():
                row = json.loads((result if result.exists() else pending).read_bytes())
                if (row["bank_id"] != bank or row["reference"] != item["answer"]
                        or any(row[key] != item[key] for key in ("question_id", "question", "question_type"))
                        or not isinstance(row["prediction"], str) or not row["prediction"].strip()):
                    raise ValueError(f"Checkpoint does not match {qid}")
                if archived is not None:
                    ku_fixed_replay.validate_replay(row, archived)
            else:
                row = predict(item, bank, memory, store, client, args, archived)
                write_json(pending, row)
            if not result.exists():
                if locomo:
                    row.update(sample_id=group.key, metrics=run_locomo.score(row["prediction"], row["reference"]))
                else:
                    row = client.grade(row, judge)
                write_json(result, row)
            rows.append(row)
            print(qid, "scored", flush=True)

    def aggregate(group):
        if locomo:
            return {"count": len(group), **{
                metric: mean(r["metrics"][metric] for r in group) for metric in ("f1", "bleu1")
            }}
        correct = sum(r["correct"] for r in group)
        return {"count": len(group), "correct": correct, "accuracy": correct / len(group)}

    summary = {
        "dataset": args.dataset, "overall": aggregate(rows),
        "by_category": {kind: aggregate([r for r in rows if r["question_type"] == kind])
                        for kind in sorted({r["question_type"] for r in rows})},
    }
    write_jsonl(output / "final-results.jsonl", rows)
    write_json(output / "summary.json", summary)
    print(json_text(summary["overall"]))


def run(args):
    groups = load_groups(args)
    data_hash = file_hash(args.data)
    if args.phase == "validate":
        print(json_text({"dataset_sha256": data_hash, **coverage(groups)}))
        return
    replay = args.phase == "replay"
    building = args.phase == "build"
    dsn = os.getenv("DUETMEM_EVAL_DSN")
    if not replay and not dsn:
        raise ValueError("Set DUETMEM_EVAL_DSN to a dedicated PostgreSQL database with pgvector")
    manifest = {
        "version": "0.2.6", "phase": args.phase, "dataset": args.dataset, "dataset_sha256": data_hash,
        "implementation_hash": runner.implementation_hash(),
        "drivers": {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
        "question_ids": [q["question_id"] for group in groups for q in group.questions],
        "model": args.model, "temperature": 0, "top_p": 1, "thinking": False,
        "context_limit": args.context_limit, "max_tokens": args.max_tokens,
        "embedder": args.embedder, "reranker": args.reranker,
    }
    banks, archive = {}, None
    if building:
        manifest.update(max_chars=3000, attempts=2, include_procedures=True)
    else:
        manifest.update(episodic_mode=args.episodic_mode, group_evidence=args.group_evidence,
                        preserve_answer=args.preserve_answer, answer_policy="grounded_retry",
                        judge_sha256=JUDGE_SHA if args.dataset == "longmemeval" else None)
        if replay:
            archive = index_unique(read_jsonl(args.archive))
            if set(manifest["question_ids"]) - archive.keys():
                raise ValueError("Archive does not cover the selected questions")
            manifest.update(archive_sha256=file_hash(args.archive))
        else:
            banks = read_banks(args.banks, manifest, groups)
            manifest.update(banks_sha256=file_hash(args.banks / "banks.json"), read_only=True)
    output = runner.output_dir(args.output, manifest, args.resume)
    client = ModelClient(args.endpoint, args.model, output, api_key=os.getenv("DUETMEM_EVAL_KEY", ""),
                         context_limit=args.context_limit, max_tokens=args.max_tokens)
    store = memory = None
    if not replay:
        store = database(dsn, read_only=not building)
        memory = duetmem.DuetMem(
            store, embed=providers.embedder(args.embedder, device="cpu"),
            rerank=None if building else providers.reranker(args.reranker, device="cpu"),
            complete=client.extract if building else None, count_tokens=lru_cache(maxsize=512)(client.count_tokens),
        )
    if building:
        build(groups, memory, store, client, output, manifest)
    else:
        evaluate(groups, banks, memory, store, client, output, args, archive)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validate", "build", "answer", "replay"))
    parser.add_argument("dataset", choices=("longmemeval", "locomo"))
    parser.add_argument("--data", type=Path, required=True, help="Path to the dataset JSON file.")
    parser.add_argument("--output", type=Path, help="New run directory, or existing directory with --resume.")
    parser.add_argument("--banks", type=Path, help="Completed build directory for read-only answering.")
    parser.add_argument("--archive", type=Path, help="LongMemEval JSONL with frozen first-round contexts.")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--question-id", action="append")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--endpoint", default=os.getenv("DUETMEM_EVAL_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model", default=os.getenv("DUETMEM_EVAL_MODEL", "Qwen3.5-9B-FP8"))
    parser.add_argument("--embedder", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--reranker", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    parser.add_argument("--context-limit", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=2000)
    parser.add_argument("--episodic-mode", choices=("off", "review", "react"), default="react")
    parser.add_argument("--group-evidence", action="store_true")
    parser.add_argument("--preserve-answer", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not 0 <= args.shard < args.split or (args.limit is not None and args.limit < 1):
        parser.error("Expected 0 <= shard < split and a positive limit")
    if args.phase != "validate" and not args.output:
        parser.error("--output is required for this phase")
    if (args.phase == "answer") != bool(args.banks):
        parser.error("--banks is required exclusively for the answer phase")
    if (args.phase == "replay") != bool(args.archive) or (
        args.phase == "replay" and (args.dataset != "longmemeval" or args.group_evidence)
    ):
        parser.error("replay requires LongMemEval, --archive and ungrouped evidence")
    if not 0 < args.max_tokens < args.context_limit:
        parser.error("Expected 0 < max-tokens < context-limit")
    try:
        run(args)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
