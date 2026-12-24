"""Replay the incremental answer stage on the pinned V0.2.1 native run.

From the repository, run python -B -m evals.knowledge_update.native_retry
--dataset DATA --archive FINAL_RESULTS --output NEW_DIR --base-url URL.
Use the original Qwen vLLM endpoint or a loopback SSH forward, including /v1.
Set DUETMEM_EVAL_KEY if the endpoint requires authentication. --question-id
selects a diagnostic subset. --resume continues an interrupted run with the
same inputs and implementation.

Baseline predictions, citations and grades come from the native archive.
Only the appended arithmetic calculation sees reconstructed final original
turns. This measures a paired answer-stage change on the historical banks.
"""

import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from duetmem import Recall
from duetmem.memory.arithmetic import ArithmeticOperand, ArithmeticResult
from tools import model_client
from . import runner
from .fixed_replay import fixed_evidence, freeze_final_turns
from .protocol import (
    JUDGE_SHA, file_hash, index_unique, json_text, read_jsonl, write_json, write_jsonl,
)

ARCHIVE_SHA = "4ceab5198349905d631f36c58bf9aa6841d4eeb592dd20078cd80e739831d7ee"
DATA_SHA = "5a6a52e1a98f85eb70dcbd6c353ee116fe5f1c1c43dd7c63afa783b9a2f41a3e"
MODEL = "Qwen3.5-9B-FP8"
CONTEXT_LIMIT = 32768
MAX_TOKENS = 2000


def _validate_endpoint(url):
    parsed = urlsplit(url)
    if (parsed.scheme not in {"http", "https"} or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.path.rstrip("/") != "/v1" or parsed.username is not None or parsed.query
            or parsed.fragment or parsed.port == 0):
        raise ValueError("Use a loopback vLLM base URL ending in /v1")


def repair_completion(protocol, qwen, messages, stage, parse):
    """Make one bounded generation. Judge retries are handled separately."""
    payload = {"model": protocol.MODEL, "messages": messages, "temperature": 0, "top_p": 1,
               "max_tokens": protocol.MAX_TOKENS, "chat_template_kwargs": {"enable_thinking": False},
               "response_format": {"type": "json_object"}}
    event = dict(qwen.context, operation=stage, request_id=uuid4().hex, generation_attempt=1,
                 model=protocol.MODEL, usage=None)
    try:
        try:
            reply = protocol.post("/v1/chat/completions", payload, 300)
        except ValueError as error:
            raise RuntimeError("The model service returned a malformed response") from error
        choice = reply["choices"][0]
        event.update(usage=reply.get("usage"), response_model=reply.get("model"),
                     finish_reason=choice["finish_reason"])
        usage = event["usage"]
        if (event["response_model"] != protocol.MODEL or not isinstance(usage, dict)
                or type(usage.get("total_tokens")) is not int or usage["total_tokens"] < 0):
            raise RuntimeError("Unexpected response model or missing token counts")
        if choice["finish_reason"] not in {"length", "stop"} or usage["total_tokens"] > protocol.CONTEXT_LIMIT:
            raise RuntimeError("Unexpected generation status or token count outside the context limit")
        if choice["finish_reason"] == "length":
            event["status"] = "truncated"
            return None
        content = choice["message"].get("content")
        if not isinstance(content, str) or not content.strip():
            event["status"] = "invalid_content"
            return None
        result = parse(content)
        event["status"] = "accepted" if result is not None else "rejected"
        return result
    except Exception as error:
        event["error_type"] = type(error).__name__
        raise
    finally:
        with qwen.journal.open("a", encoding="utf-8") as stream:
            stream.write(json_text(event) + "\n")


def predict_row(item, baseline, *, protocol, qwen):
    row = {key: baseline[key] for key in (
        "question_id", "question_type", "question", "reference", "prediction", "abstain", "cited_evidence_ids",
        "question_attempt", "memory_sha256", "answer_mode", "correct", "judge_response", "judge_protocol",
        "judge_response_model", "judge_attempts",
    )}
    row.update(dataset="longmemeval", answer_policy="grounded_retry", baseline_correct=baseline["correct"],
               baseline_prediction=baseline["prediction"], judge_reused=True)
    if row["answer_mode"] != "arithmetic":
        return row

    archived = baseline["arithmetic_result"]
    result = ArithmeticResult(**{**archived,
        "evidence_ids": tuple(archived["evidence_ids"]), "gaps": tuple(archived["gaps"]),
        "operands": tuple(ArithmeticOperand(**entry) for entry in archived["operands"]),
    })
    snapshot, _ = freeze_final_turns(item, baseline)
    evidence, _ = fixed_evidence(snapshot)
    recall = Recall(facts=(), policies=(), evidence=evidence, bundles=(), raw_evidence=evidence)
    mode, _, calculation = runner.answer_request(snapshot, "grounded")
    if mode != "arithmetic" or calculation.operation != result.operation:
        raise ValueError(f"V0.2.1 arithmetic route mismatch: {row['question_id']}")
    qwen.context = {"question_id": row["question_id"], "question_attempt": row["question_attempt"],
                    "phase": "answer", "session_ids": [], "answer_mode": mode}
    result, details = runner.retry_grounded_arithmetic(
        calculation, snapshot, recall, result,
        complete=lambda messages, stage, parse: repair_completion(protocol, qwen, messages, stage, parse),
        count=protocol.count_prompt, budget=protocol.CONTEXT_LIMIT - protocol.MAX_TOKENS,
    )
    row.update(arithmetic_result=asdict(result), **details, evidence_block_sha256=snapshot["evidence_block_sha256"],
               included_evidence_ids=[entry.id for entry in evidence], prediction=result.answer,
               abstain=result.status != "complete", cited_evidence_ids=list(result.evidence_ids))
    return row


def replay_row(item, baseline, directory, *, protocol, qwen, judge):
    checkpoint = directory / (baseline["question_id"] + ".json")
    if checkpoint.exists():
        return json.loads(checkpoint.read_bytes())
    pending = checkpoint.with_suffix(".prediction")
    if pending.exists():
        row = json.loads(pending.read_bytes())
    else:
        row = predict_row(item, baseline, protocol=protocol, qwen=qwen)
        if row["prediction"] != baseline["prediction"]:
            write_json(pending, row)
    if row["prediction"] != baseline["prediction"]:
        row = protocol.grade(row, judge)
        row["judge_reused"] = False
    write_json(checkpoint, row)
    return row


def summarize(rows, journal):
    phases = Counter()
    calls = Counter()
    missing_usage = 0
    for event in read_jsonl(journal) if journal.exists() else ():
        phase = event["phase"]
        calls[phase] += 1
        if event.get("usage"):
            phases[phase] += event["usage"]["total_tokens"]
        else:
            missing_usage += 1
    scores = [r["correct"] - r["baseline_correct"] for r in rows]
    correct = sum(r["correct"] for r in rows)
    return {"archive_sha256": ARCHIVE_SHA, "questions": len(rows), "correct": correct,
            "accuracy": correct / len(rows), "baseline_correct": sum(r["baseline_correct"] for r in rows),
            "wins": scores.count(1), "losses": scores.count(-1),
            "changed": sum(r["baseline_prediction"] != r["prediction"] for r in rows),
            "rejudged": sum(not r["judge_reused"] for r in rows),
            "repair_status": dict(Counter(r["repair_status"] for r in rows if "repair_status" in r)),
            "additional_calls_by_phase": dict(calls), "additional_tokens_by_phase": dict(phases),
            "additional_total_tokens": sum(phases.values()), "calls_missing_usage": missing_usage}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8002/v1")
    parser.add_argument("--question-id", action="append")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    _validate_endpoint(args.base_url)
    if file_hash(args.archive) != ARCHIVE_SHA or file_hash(args.dataset) != DATA_SHA:
        raise ValueError("The native V0.2.1 archive and matching dataset are required")
    judge = runner.load_judge()
    items = index_unique(json.loads(args.dataset.read_bytes()))
    baseline = index_unique(read_jsonl(args.archive))
    if items.keys() != baseline.keys():
        raise ValueError("Archive and dataset contain different questions")
    selected = set(args.question_id or items)
    if selected - items.keys():
        raise ValueError("Unknown question ID")
    ids = [qid for qid in items if qid in selected]
    manifest = {"stage": "native_incremental_answer_replay", "answer_policy": "grounded_retry",
                "model": MODEL, "judge_protocol": judge.PROTOCOL_VERSION, "judge_sha256": JUDGE_SHA,
                "baseline": "qwen9b-v2.1-20261122", "archive_sha256": ARCHIVE_SHA, "dataset_sha256": DATA_SHA,
                "model_client_sha256": file_hash(model_client.__file__), "implementation_hash": runner.implementation_hash(),
                "question_ids": ids, "context_limit": CONTEXT_LIMIT, "max_output": MAX_TOKENS}
    output = runner.output_dir(args.output, manifest, args.resume)
    client = model_client.ModelClient(args.base_url, MODEL, output, api_key=os.getenv("DUETMEM_EVAL_KEY", ""),
                                      context_limit=CONTEXT_LIMIT, max_tokens=MAX_TOKENS)
    checkpoints = output / "results"
    checkpoints.mkdir(exist_ok=True)
    rows = [replay_row(items[qid], baseline[qid], checkpoints, protocol=client, qwen=client, judge=judge)
            for qid in ids]
    write_jsonl(output / "final-results.jsonl", rows)
    summary = summarize(rows, client.journal)
    write_json(output / "summary.json", summary)
    print(json_text(summary))


if __name__ == "__main__":
    main()
