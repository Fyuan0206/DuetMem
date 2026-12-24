"""Shared V0.2.6 answer routing and verification for both benchmarks.

Run via python -m tools.benchmark from the source checkout.
"""

from dataclasses import asdict, replace
from hashlib import sha256
import json
import re
from uuid import uuid4


DEFAULT_EPISODIC_MODE = "review"
SCOPED_OUTPUT_POLICY = "grounded_direct_scoped_v1"

_RECENT_VERSION = re.compile(
    r"^\s*(?:what|which|who)\b[^?]*\b(?:most recent(?:ly)?|latest|last (?:bought|purchased|acquired))\b", re.I,
)
_REQUESTED_ITEMS = re.compile(
    r"^\s*(?:what|which|who)\s+(?:are|were)\s+(?:(?:the|my|our|your)\s+)?"
    r"(?:two|three|four|five|six|seven|eight|nine|ten|[2-9]\d*|1\d+)\b", re.I,
)
_SCOPED_DURATION = re.compile(r"^\s*how long\b", re.I)


def scoped_answer_messages(messages, question, *, mode, plan, answer):
    from duetmem.memory.answer_policy import direct_answer_messages
    from duetmem.memory.answering import recall_prompt
    from duetmem.memory.query import period_reference

    if mode not in {"recall", "temporal", "time_lookup"}:
        return messages, "preserved"
    style, _ = recall_prompt(question, intent=plan.intent)
    if style == "ordinary" and _RECENT_VERSION.match(question):
        _, system = recall_prompt(question, intent="previous")
        return [{**messages[0], "content": system}, *messages[1:]], "version_prompt"
    if mode == "recall" and style == "ordinary" and _REQUESTED_ITEMS.match(question):
        return [{**messages[0], "content": answer.INTEGRATION_SYSTEM}, *messages[1:]], "integration_prompt"
    if (style in {"comparison", "revision"} or plan.intent in {
            "aggregate", "compare", "quantity_compare", "temporal_order", "temporal_relation",
        } or plan.time_range is not None or period_reference(question) or _SCOPED_DURATION.match(question)):
        return messages, "preserved"
    direct = direct_answer_messages(messages, question, mode=mode)
    return direct, "direct_prompt" if direct is not messages else "preserved"


def calculation_messages(mode, calculation, item, recalled, context, when, integration, temporal):
    if mode == "temporal_compute":
        return temporal.temporal_messages(calculation, item["question"], context, asked_at=when.isoformat())
    if mode == "integration_compute":
        return integration.integration_binding_messages(
            calculation, item["question"], recalled.evidence, asked_at=when.isoformat(), context=context,
        )
    return None


def temporal_source_groups(calculation, recalled):
    """Match retained retrieval groups to the solver's event order."""
    if len(calculation.events) != 2:
        return None
    sources = {item.id: item for item in recalled.evidence}
    groups = {group.anchor: tuple(sources[source_id] for source_id in group.source_ids)
              for group in recalled.evidence_groups}
    ordered = tuple(groups.get(event, ()) for event in calculation.events)
    return ordered if all(ordered) else None


def reflect_episodic(question, when, baseline, recalled, *, render, count, budget, complete,
                     recall_more, parse_answer, prefer_firsthand):
    """Review, then verify any substantive revision before replacing the first answer."""
    from psycopg import Error as PostgresError

    from duetmem.memory.episodic import (
        parse_reflection, parse_revision_verification, reflection_messages, revision_verification_messages,
    )

    trace = {
        "status": "kept",
        "initial_prediction": baseline["prediction"],
        "initial_cited_evidence_ids": list(baseline["cited_evidence_ids"]),
        "initial_abstain": baseline["abstain"],
        "actions": [],
        "supplemental_evidence_ids": [],
    }
    current = recalled
    updated = dict(baseline, episodic_reflection=trace)
    gap = None
    stages = ("episodic_review", "episodic_review_after_recall") if recall_more else ("episodic_review",)
    for stage in stages:
        allow_recall = recall_more is not None and stage == "episodic_review"
        context = render(current)
        messages = reflection_messages(
            question, asked_at=when, context=context, prediction=baseline["prediction"],
            evidence_ids=list(baseline["cited_evidence_ids"]), abstain=baseline["abstain"],
            allow_recall=allow_recall, gap=gap,
        )
        try:
            tokens = count(messages)
            if tokens > budget:
                trace["status"] = "over_budget"
                break
            sources = {item.id: item for item in current.evidence}
            response = complete(messages, stage, lambda text: parse_reflection(
                text, sources, allow_recall=allow_recall, parse_answer=parse_answer,
            ))
        except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as error:
            trace.update(status="review_failed", error_type=type(error).__name__)
            break
        if response is None:
            trace["status"] = "invalid_review"
            break
        trace["actions"].append(response)
        if response["action"] == "keep":
            break
        if response["action"] == "recall":
            gap = response["gap"]
            try:
                extra = recall_more(response["query"], frozenset(sources))
            except (OSError, PostgresError, RuntimeError, ValueError) as error:
                trace.update(status="recall_failed", error_type=type(error).__name__)
                break
            if not extra:
                trace["status"] = "no_new_evidence"
                break
            trace["supplemental_evidence_ids"] = [item.id for item in extra]
            current = replace(current, evidence=(*current.evidence, *extra),
                              raw_evidence=(*current.raw_evidence, *extra))
            continue
        citations = response["evidence_ids"]
        if prefer_firsthand and not any(
            sources[source_id].role in {"user", "tool", "feedback"} for source_id in citations
        ):
            trace["status"] = "no_firsthand_support"
            break
        if (
            response["answer"].strip() == (baseline["prediction"] or "").strip()
            and response["abstain"] == baseline["abstain"]
        ):
            break
        verification = revision_verification_messages(question, when, context, baseline, response)
        try:
            if count(verification) > budget:
                trace.update(status="revision_verification_failed", verification_error="over_budget")
                break
            accepted = complete(verification, "episodic_verify_revision", parse_revision_verification)
        except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as error:
            trace.update(status="revision_verification_failed", verification_error=type(error).__name__)
            break
        if accepted is not True:
            trace["status"] = "revision_unconfirmed" if accepted is False else "revision_verification_failed"
            break
        trace["status"] = "revised"
        updated.update(
            prediction=response["answer"], abstain=response["abstain"], cited_evidence_ids=citations,
            answer_path="episodic_reflection", answer_messages=messages, answer_prompt_tokens=tokens,
            reflection_memory_context=context,
            reflection_included_evidence_ids=list(sources),
        )
        break
    return updated


def predict(item, bank, memory, store, qwen, protocol, native, original, answer, retry, *,
            episodic_mode=DEFAULT_EPISODIC_MODE, group_evidence=False, fixed_recall=None,
            render_context=None, preserve_answer=False, scoped_output=False):
    from duetmem.memory import integration, temporal
    from duetmem.memory.answer_policy import OUTPUT_POLICY, direct_answer_messages
    from duetmem.memory.query import is_episodic_query, is_past_artifact_query, plan_query

    qid = item["question_id"]
    attempt = uuid4().hex
    when = original.timestamp(item["question_date"])
    cutoff = when.replace(hour=23, minute=59, second=59, microsecond=999999)
    snapshot = {"question": item["question"], "asked_at": when.isoformat(), "as_of": cutoff.isoformat()}
    mode, builder, calculation = answer.answer_request(snapshot, "grounded_retry")
    plan = plan_query(item["question"], asked_at=when)
    qwen.context = dict(question_id=qid, question_attempt=attempt, phase="answer", session_ids=[], answer_mode=mode)
    if fixed_recall is None:
        expected = {f"{qid}:{sid}:{i}" for sid, turns in zip(item["haystack_session_ids"], item["haystack_sessions"],
                                                              strict=True) for i in range(len(turns))}
        if {turn.id for turn in store.get_evidence(bank, sorted(expected))} != expected:
            raise RuntimeError(f"Missing memory bank or incomplete original turns for {qid}")

    def render(recall):
        context = native.render(recall)
        return render_context(context) if render_context is not None else context

    verified_messages = None
    verified_tokens = None
    binding_messages = None
    binding_tokens = None
    source_groups = None
    extraction_error = None
    budgets = (None,) if fixed_recall is not None else range(24_000, -1, -2_000)
    for budget in budgets:
        if fixed_recall is None:
            trace = {}
            recalled = memory.recall(
                bank, item["question"], asked_at=cutoff, token_budget=budget, trace=trace,
                group_evidence=group_evidence,
            )
            context = render(recalled)
        else:
            recalled, trace, context = fixed_recall
            if render_context is not None:
                context = render_context(context)
        base_messages = builder(snapshot, context)
        if preserve_answer:
            messages, output_status = base_messages, "preserved"
        elif scoped_output:
            messages, output_status = scoped_answer_messages(
                base_messages, item["question"], mode=mode, plan=plan, answer=answer,
            )
        else:
            messages = direct_answer_messages(base_messages, item["question"], mode=mode)
            output_status = "direct_prompt" if messages is not base_messages else "preserved"
        prompt_tokens = protocol.count_prompt(messages)
        if messages is not base_messages and prompt_tokens + protocol.MAX_TOKENS > protocol.CONTEXT_LIMIT:
            messages = base_messages
            prompt_tokens = protocol.count_prompt(messages)
            output_status = "preserved"
        candidate = calculation_messages(mode, calculation, item, recalled, context, when, integration, temporal)
        verified_messages = verified_tokens = None
        if candidate is not None:
            candidate_tokens = protocol.count_prompt(candidate)
            if candidate_tokens + protocol.MAX_TOKENS <= protocol.CONTEXT_LIMIT:
                verified_messages, verified_tokens = candidate, candidate_tokens
        binding_messages = binding_tokens = None
        if mode == "temporal_compute":
            source_groups = temporal_source_groups(calculation, recalled)
            if source_groups is not None:
                candidate = temporal.temporal_binding_messages(
                    calculation, item["question"], recalled.evidence,
                    asked_at=when, context=context, source_groups=source_groups,
                )
                candidate_tokens = protocol.count_prompt(candidate)
                if candidate_tokens + protocol.MAX_TOKENS <= protocol.CONTEXT_LIMIT:
                    binding_messages, binding_tokens = candidate, candidate_tokens
        if prompt_tokens + protocol.MAX_TOKENS <= protocol.CONTEXT_LIMIT:
            break
    else:
        raise ValueError("No answer request fits the native context budget")

    if mode in {"temporal_compute", "integration_compute"}:
        result = None
        attempts = []
        for method, request, tokens in (
            ("grouped_date_binding", binding_messages, binding_tokens),
            ("original_extraction", verified_messages, verified_tokens),
        ):
            if request is None:
                continue
            raw = None
            extraction_error = None
            try:
                raw, text, _ = qwen.complete(request, mode, {"type": "json_object"}, lambda text: text)
                payload = json.loads(text)
                if method == "grouped_date_binding":
                    proposed = temporal.evaluate_bound_temporal(
                        calculation, item["question"], recalled.evidence, payload, source_groups=source_groups,
                    )
                elif mode == "temporal_compute":
                    proposed = temporal.evaluate_temporal(calculation, item["question"], recalled.evidence, payload)
                else:
                    proposed = integration.evaluate_integration(calculation, item["question"], recalled.evidence, payload)
            except (RuntimeError, ValueError) as error:
                proposed = None
                extraction_error = f"{type(error).__name__}: {error}"
            checked = asdict(proposed) if proposed is not None else None
            attempts.append({"method": method, "result": checked, "error": extraction_error})
            if proposed is not None and proposed.status == "complete" and proposed.evidence_ids:
                result = dict(
                    prediction=proposed.answer, abstain=False,
                    cited_evidence_ids=list(proposed.evidence_ids),
                    answer_path="verified_" + mode.split("_")[0],
                    verified_result=checked, verified_extraction=raw,
                    answer_messages=request, answer_prompt_tokens=tokens, verification_method=method,
                )
                break
            result = dict(verified_result=checked, verified_extraction=raw, extraction_error=extraction_error)
        if result is None or "prediction" not in result:
            grounded = original.ground_prediction(messages, item["question"], recalled, None, qwen, answer)
            grounded["answer_path"] = "grounded_fallback" if attempts else "grounded"
            grounded.update(result or {})
            result = grounded
        result["verification_attempts"] = attempts
    elif calculation is None:
        result = original.ground_prediction(messages, item["question"], recalled, None, qwen, answer)
        result["answer_path"] = "grounded"
    else:
        raw = initial = None
        retry_trace = {}
        extraction_error = None
        try:
            raw, text, _ = qwen.complete(messages, "answer", {"type": "json_object"}, lambda text: text)
            initial = answer.evaluate_arithmetic(
                calculation, item["question"], recalled.evidence, json.loads(text),
            )
        except (RuntimeError, ValueError) as error:
            extraction_error = f"{type(error).__name__}: {error}"
        if initial is not None:
            def complete(prompt, stage, parse):
                retry_trace["messages"] = prompt

                def parse_recorded(text):
                    retry_trace["model_output"] = text
                    return parse(text)

                return retry.repair_completion(protocol, qwen, prompt, stage, parse_recorded)

            final, details = answer.retry_grounded_arithmetic(
                calculation, snapshot, recalled, initial, complete=complete, count=protocol.count_prompt,
                budget=protocol.CONTEXT_LIMIT - protocol.MAX_TOKENS,
            )
        else:
            final, details = None, {"answer_path": "grounded"}
        if final is not None and final.status == "complete" and final.evidence_ids:
            result = dict(prediction=final.answer, abstain=False,
                          cited_evidence_ids=list(final.evidence_ids), arithmetic_result=asdict(final),
                          initial_arithmetic_result=asdict(initial), arithmetic_extraction=raw,
                          arithmetic_retry=retry_trace, **details)
        else:
            # Verification could not establish the count or total. Keep the
            # grounded answer as the fallback instead of returning "unknown".
            fallback_messages = answer.arithmetic_fallback_messages(calculation, snapshot, context)
            result = original.ground_prediction(fallback_messages, item["question"], recalled, None, qwen, answer)
            result.update({
                **details, "answer_path": "grounded_fallback",
                "arithmetic_result": asdict(final) if final is not None else None,
                "initial_arithmetic_result": asdict(initial) if initial is not None else None,
                "arithmetic_extraction": raw, "arithmetic_retry": retry_trace,
                "arithmetic_error": extraction_error,
                "answer_prompt_tokens": protocol.count_prompt(fallback_messages),
            })
    question = item["question"]
    episodic_eligible = is_episodic_query(question, plan=plan)
    verification = result.get("verified_result") or result.get("arithmetic_result") or {}
    if (episodic_mode != "off" and episodic_eligible
            and not (verification.get("status") == "complete" and result["cited_evidence_ids"])):
        prefer_firsthand = not is_past_artifact_query(question)

        def recall_more(query, seen):
            if fixed_recall is not None:
                return ()  # Keep the original ReAct choice, with no supplemental evidence in this arm.
            return memory.recall_episodic_evidence(
                bank, query, asked_at=cutoff, exclude_ids=seen, token_budget=2_048,
                prefer_firsthand=prefer_firsthand,
            )

        result = reflect_episodic(
            question, when.isoformat(), result, recalled,
            render=render if fixed_recall is None else lambda _: context,
            count=protocol.count_prompt, budget=protocol.CONTEXT_LIMIT - protocol.MAX_TOKENS,
            complete=lambda request, stage, parse: retry.repair_completion(protocol, qwen, request, stage, parse),
            recall_more=recall_more if episodic_mode == "react" else None,
            parse_answer=answer.parse_answer, prefer_firsthand=prefer_firsthand,
        )
    answer_tokens = result.pop("answer_prompt_tokens", prompt_tokens)
    return dict(**result, dataset="longmemeval", question_id=qid, question=item["question"],
                question_type=item["question_type"], reference=item["answer"], bank_id=bank,
                question_attempt=attempt, answer_mode=mode, answer_policy="grounded_retry",
                output_policy=("unmodified" if preserve_answer else
                               SCOPED_OUTPUT_POLICY if scoped_output else OUTPUT_POLICY),
                output_status=output_status,
                episodic_eligible=episodic_eligible, episodic_mode=episodic_mode,
                memory_sha256=sha256(context.encode()).hexdigest(), memory_context=context,
                answer_prompt_tokens=answer_tokens, memory_budget=budget,
                evidence_groups=[asdict(group) for group in recalled.evidence_groups],
                retrieved_count=len(recalled.evidence),
                recall_trace=original.recall_diagnostics(trace, recalled) if fixed_recall is None else trace)
