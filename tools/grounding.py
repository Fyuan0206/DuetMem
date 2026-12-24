"""Evidence traces and answer validation shared with the native V0.2.1 protocol."""

from dataclasses import asdict
import json

from evals.knowledge_update.protocol import parse_time as timestamp

__all__ = ["timestamp", "recall_diagnostics", "ground_prediction", "grounded_answer_schema"]


def recall_diagnostics(trace, recalled):
    """Keep stage ranks and provenance without duplicating the dialogue text."""
    def fact_sources(fact):
        return {
            "key": list(fact.key),
            "valid_from": fact.valid_from.isoformat(),
            "valid_to": fact.valid_to.isoformat() if fact.valid_to else None,
            "evidence_ids": list(fact.evidence_ids),
        }

    time_range = trace["time_range"]
    return {
        "intent": trace["intent"],
        "asked_at": trace["asked_at"].isoformat(),
        "target_at": trace["target_at"].isoformat(),
        "time_range": [time.isoformat() for time in time_range] if time_range else None,
        "retrieval": trace["retrieval"],
        "anchors": trace["anchors"],
        "merged_raw_ids": [evidence.id for evidence in trace["candidates"]],
        "selected_event_ids": trace["event_ids"],
        "selected_fact_sources": [fact_sources(fact) for fact in trace["selected_facts"]],
        "included_raw_ids": [evidence.id for evidence in recalled.raw_evidence],
        "included_event_ids": [event.id for event in recalled.events],
        "included_fact_sources": [fact_sources(fact) for fact in trace["included_facts"]],
        "included_history_sources": [fact_sources(fact) for fact in recalled.history],
        "included_evidence_ids": trace["included_evidence_ids"],
        "included_session_ids": trace["included_sessions"],
        "bundle_count": trace["bundle_count"],
        "dropped": trace["dropped"],
        "unsupported": trace["unsupported"],
    }


def grounded_answer_schema(evidence_ids):
    citations = {"type": "array", "items": {"type": "string"}}
    if evidence_ids:
        citations["items"]["enum"] = list(evidence_ids)
    else:
        citations["maxItems"] = 0
    return {"type": "json_schema", "json_schema": {"name": "grounded_answer", "strict": True, "schema": {
        "type": "object", "required": ["answer", "evidence_ids", "abstain"],
        "properties": {"answer": {"type": "string"}, "evidence_ids": citations,
                       "abstain": {"type": "boolean"}},
        "additionalProperties": False,
    }}}


def ground_prediction(messages, question, recalled, arithmetic, qwen, answer_protocol):
    if arithmetic is not None:
        _, result, _ = qwen.complete(
            messages, "answer", {"type": "json_object"},
            lambda text: answer_protocol.evaluate_arithmetic(
                arithmetic, question, recalled.evidence, json.loads(text)),
        )
        return {"prediction": result.answer, "cited_evidence_ids": result.evidence_ids,
                "abstain": result.status != "complete", "arithmetic_result": asdict(result)}

    allowed = dict.fromkeys(evidence.id for evidence in recalled.evidence)
    _, answer, _ = qwen.complete(
        messages, "answer", grounded_answer_schema(allowed),
        lambda text: answer_protocol.parse_answer(text, allowed),
    )
    return {"prediction": answer["answer"], "cited_evidence_ids": answer["evidence_ids"],
            "abstain": answer["abstain"]}
