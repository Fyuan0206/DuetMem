"""Keep narrow lookups concise without changing prompts for synthesis tasks."""

import re

from .answering import recall_style


OUTPUT_POLICY = "grounded_direct_v1"

_SCALAR_QUESTION = re.compile(
    r"^\s*(?:when|where|who|whose|which|what|how\s+(?:many|much|old|long|far))\b", re.I,
)
_COMPLEX_QUESTION = re.compile(
    r"\b(?:both|each|per|respectively|all|across|combined|total|altogether|difference|"
    r"compare|explain|reason|list|suggest|recommend|advice|examples|why|sequence|chronological)\b"
    r"|\bwhat\s+(?:could|should|would|led|caused)\b|\b(?:earliest|latest)\s+to\s+(?:earliest|latest)\b"
    r"|\border\s+(?:of|in which)\b|\band\s+(?:what|when|where|who|which|how|why)\b", re.I,
)
_DIRECT_INSTRUCTION = (
    "When returning the answer field, give the requested name, date, number, list, or phrase directly in "
    "the shortest complete form supported by the evidence. Omit repeated question details and incidental "
    "explanations. Keep every requested item and all needed qualifications, units, and uncertainty. "
    "Preserve any reasons or context necessary to answer the question, and follow the existing citation, "
    "JSON, evidence, and abstention requirements."
)


def direct_answer_messages(messages: list[dict[str, str]], question: str, *, mode: str) -> list[dict[str, str]]:
    """Apply one answer-format instruction to direct retrieval requests."""
    if (mode not in {"recall", "temporal", "time_lookup"} or not _SCALAR_QUESTION.match(question)
            or _COMPLEX_QUESTION.search(question) or question.count("?") > 1
            or recall_style(question) in {"comparison", "revision"}):
        return messages
    system, *rest = messages
    return [{**system, "content": system["content"] + "\n\n" + _DIRECT_INSTRUCTION}, *rest]
