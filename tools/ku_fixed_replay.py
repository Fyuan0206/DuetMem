"""Replay the exact first-round context from a DuetMem LongMemEval answer."""

from copy import deepcopy
from hashlib import sha256

from duetmem import Recall
from evals.knowledge_update.fixed_replay import fixed_evidence, freeze_final_turns


def _check_context(row):
    qid = row["question_id"]
    context = row.get("memory_context")
    if not isinstance(context, str) or sha256(context.encode()).hexdigest() != row.get("memory_sha256"):
        raise ValueError(f"Memory hash mismatch: {qid}")
    reflection = row.get("episodic_reflection", {})
    if (row.get("evidence_groups") not in ([], ()) or not isinstance(reflection, dict)
            or reflection.get("supplemental_evidence_ids")):
        raise ValueError(f"Unexpected grouped or supplemented evidence: {qid}")
    return context


def frozen_recall(item, archived):
    """Rebuild the original turns for verification, keeping the full archived prompt body."""
    snapshot, _ = freeze_final_turns(item, archived)
    evidence, _ = fixed_evidence(snapshot)
    context = _check_context(archived)
    if any(f"[{turn.id}]" not in context for turn in evidence):
        raise ValueError(f"Archived context lacks original turns: {item['question_id']}")
    # Keep the trusted archive separate from any mutable trace returned by predict().
    trace = deepcopy(archived["recall_trace"])
    by_id = {turn.id: turn for turn in evidence}
    raw_ids = trace.get("included_raw_ids")
    if (not isinstance(raw_ids, list) or any(not isinstance(key, str) or key not in by_id for key in raw_ids)
            or len(set(raw_ids)) != len(raw_ids)):
        raise ValueError(f"Invalid raw evidence IDs: {item['question_id']}")
    recalled = Recall(
        facts=(), policies=(), evidence=evidence, bundles=(),
        raw_evidence=tuple(by_id[key] for key in raw_ids),
        unsupported=tuple(trace["unsupported"]), dropped=trace["dropped"],
    )
    return recalled, trace, context


def validate_replay(row, archived) -> None:
    """Reject changed context, reordered evidence or out-of-scope citations before grading."""
    context = _check_context(row)
    expected = archived["recall_trace"]["included_evidence_ids"]
    citations = row.get("cited_evidence_ids")
    if (row["question_id"] != archived["question_id"] or context != archived["memory_context"]
            or row["memory_sha256"] != archived["memory_sha256"]
            or row.get("retrieved_count") != len(expected)
            or row.get("recall_trace", {}).get("included_evidence_ids") != expected
            or not isinstance(citations, (list, tuple)) or any(key not in expected for key in citations)):
        raise ValueError(f"Fixed evidence changed: {archived['question_id']}")
