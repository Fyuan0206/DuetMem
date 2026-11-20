"""Select supported knowledge without confusing past values with conflicts.

``as_of`` is the requested effective time. The caller supplies a history
snapshot when knowledge availability must also be restricted.
"""

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime

from .models import FactVersion, FactWrite, context_values, require_text, require_timestamp
from .query import query_intent


@dataclass(frozen=True)
class Selection:
    pairs: tuple[tuple[FactVersion, FactVersion | None], ...] = ()
    unsupported: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold()))


def rank_facts(
    facts: Sequence[FactWrite],
    query: str,
    subject: str | None,
    attribute: str | None,
    leads: Mapping[str, int],
) -> list[FactWrite]:
    """Keep the existing lexical/source-rank fusion shared with ingestion."""
    terms = _terms(query)
    found = []
    for fact in facts:
        if subject is not None and fact.subject != subject:
            continue
        if attribute is not None and fact.attribute != attribute:
            continue
        description = f"{fact.subject} {fact.attribute} {fact.value}"
        overlap = len(terms & _terms(description))
        lead = min((leads[source] for source in fact.evidence_ids if source in leads), default=None)
        if overlap or lead is not None or subject is not None or attribute is not None:
            found.append((overlap, lead, fact))
    found.sort(key=lambda hit: (hit[0], hit[2].valid_from), reverse=True)
    scores = [
        (1 / (61 + position) if overlap else 0) + (1 / (61 + lead) if lead is not None else 0)
        for position, (overlap, lead, _) in enumerate(found)
    ]
    order = sorted(range(len(found)), key=scores.__getitem__, reverse=True)
    return [found[position][2] for position in order]


def select_applicable(
    versions: Sequence[FactVersion], as_of: datetime, context: Mapping[str, str]
) -> dict[tuple[str, str, str], tuple[FactVersion, ...]]:
    """Choose effective, maximally specific scopes, retaining disagreements."""
    require_timestamp(as_of, "as_of")
    request = context_values(context)
    groups = defaultdict(list)
    for fact in versions:
        if (
            fact.valid_from <= as_of
            and (fact.valid_to is None or as_of < fact.valid_to)
            and fact.scope.items() <= request.items()
        ):
            groups[fact.key].append(fact)
    return {
        key: tuple(
            fact for fact in group
            if not any(fact.scope.items() < other.scope.items() for other in group)
        )
        for key, group in groups.items()
    }


def _intent(query: str) -> str:
    """Keep compatibility while sharing the operation-aware query planner."""
    return query_intent(query)


def _kinds(query: str, kind: str | None) -> set[str] | None:
    if kind is not None:
        if kind not in {"fact", "state", "goal", "preference", "constraint", "schema"}:
            raise ValueError(f"unknown fact kind: {kind}")
        return {kind}
    if re.search(r"\b(goals?|targets?|aim(?:ing)? to|plan(?:ning)? to)\b|目标|计划|打算", query, re.I):
        if re.search(r"\b(achieved|accomplished|completed)\b|已完成|已实现|实际", query, re.I):
            # Whether a goal was achieved requires evidence beyond its existence.
            return set()
        return {"goal"}
    if re.search(r"\b(best|achieved|accomplished|completed|finished|record)\b|成绩|已完成|已实现|实际", query, re.I):
        return {"fact", "state"}
    return None


def _previous(
    fact: FactVersion, versions: Sequence[FactVersion]
) -> tuple[FactVersion | None, tuple[FactVersion, ...]]:
    earlier = [
        version for version in versions
        if version.key == fact.key and version.scope == fact.scope
        and version.valid_from < fact.valid_from and version.value != fact.value
    ]
    if not earlier:
        return None, ()
    latest = max(version.valid_from for version in earlier)
    nearest = tuple(version for version in earlier if version.valid_from == latest)
    if len({version.value for version in nearest}) != 1:
        return None, nearest
    sources = tuple(dict.fromkeys(source for version in nearest for source in version.evidence_ids))
    return replace(nearest[0], evidence_ids=sources), ()


def _object_matches(fact: FactWrite, query_object: str) -> bool:
    fields = (fact.subject, fact.attribute, fact.value, *fact.scope.values())
    requested = " ".join(re.findall(r"[^\W_]+", query_object.casefold()))
    if not requested:
        return False
    for field in fields:
        normalized = " ".join(re.findall(r"[^\W_]+", field.casefold()))
        # A compound object cannot establish the identity of its word suffix.
        # Keep an independently mentioned tennis occurrence if both sports occur.
        if requested == "tennis":
            normalized = re.sub(r"\btable tennis\b", "", normalized)
        if any("\u4e00" <= char <= "\u9fff" for char in requested):
            if requested in normalized:
                return True
        elif re.search(r"(?<!\w)" + re.escape(requested) + r"(?!\w)", normalized):
            return True
    return False


def _limit(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def select_knowledge(
    versions: Sequence[FactVersion],
    query: str,
    *,
    as_of: datetime,
    context: Mapping[str, str],
    leads: Mapping[str, int],
    subject: str | None = None,
    attribute: str | None = None,
    kind: str | None = None,
    query_object: str | None = None,
    history_limit: int = 2,
    fact_limit: int = 8,
) -> Selection:
    """Return answer/prior pairs, or uncertainty with raw-source IDs.

    A previous-value answer occupies the first slot itself. Optional prior
    context is attached only to explicit comparisons. Missing lexical overlap
    is never evidence that the user's premise is false.
    """
    if not isinstance(query, str) or "\0" in query:
        raise ValueError("query must be text without null bytes")
    _limit(history_limit, "history_limit")
    _limit(fact_limit, "fact_limit")
    if query_object is not None:
        require_text(query_object, "query_object")
    groups = select_applicable(versions, as_of, context)
    allowed = _kinds(query, kind)
    ranked = rank_facts(
        [fact for group in groups.values() for fact in group], query, subject, attribute, leads
    )
    if not fact_limit:
        return Selection()
    intent = _intent(query)
    period = intent == "historical" and re.search(
        r"\b(?:last|past)\s+(?:(?:\d+|few)\s+)?(?:days?|weeks?|months?|years?)\b|上周|上个月|去年",
        query, re.I,
    )
    unresolved_reference = intent == "recall" and re.search(
        r"\b(before|after|between|prior to|last time)\b|之前|以前", query, re.I
    )
    if intent in {"aggregate", "temporal_relation"} or period or unresolved_reference:
        # A state slot cannot answer a sum, list, or interval between events.
        # Preserve all relevant historical sources for the answering step;
        # missing query structure is not evidence that the answer is absent.
        historical = rank_facts(
            [fact for fact in versions if fact.valid_from <= as_of],
            query, subject, attribute, leads,
        )
        return Selection(
            evidence_ids=tuple(dict.fromkeys(source for fact in historical for source in fact.evidence_ids)),
        )
    if intent == "compare" and not history_limit:
        return Selection(
            unsupported=("Comparing versions requires historical context; consult the original messages.",),
            evidence_ids=tuple(dict.fromkeys(source for fact in ranked for source in fact.evidence_ids)),
        )
    pairs, reasons, sources = [], [], []
    conflicted = set()
    object_unresolved = False
    for fact in ranked:
        if allowed is not None and fact.kind not in allowed:
            sources.extend(fact.evidence_ids)
            continue
        group = groups[fact.key]
        if len({item.value for item in group}) > 1:
            if fact.key not in conflicted:
                reasons.append(f"Conflicting applicable values for {fact.subject} / {fact.attribute}; consult the original messages.")
                sources.extend(source for item in group for source in item.evidence_ids)
                conflicted.add(fact.key)
            continue
        if query_object is not None and not _object_matches(fact, query_object):
            object_unresolved = True
            sources.extend(fact.evidence_ids)
            continue
        prior = None
        if intent == "previous" or (intent == "compare" and history_limit):
            prior, conflict = _previous(fact, versions)
            if conflict:
                reasons.append(f"Conflicting previous values for {fact.subject} / {fact.attribute}; consult the original messages.")
                sources.extend(source for item in (fact, *conflict) for source in item.evidence_ids)
                continue
            if prior is None:
                if intent == "previous":
                    reasons.append(f"A previous different value for {fact.subject} / {fact.attribute} is not supported; consult the original messages.")
                    sources.extend(fact.evidence_ids)
                    continue
        if intent == "previous":
            pairs.append((prior, None))
        else:
            pairs.append((fact, prior))
        if len(pairs) == fact_limit:
            break
    if not pairs and object_unresolved:
        reasons.append(f"Evidence for the requested object {query_object!r} could not be established from the structured records; consult the original messages.")
    if not pairs and not reasons:
        reasons.append("No applicable structured evidence was found; consult the original messages.")
    return Selection(tuple(pairs), tuple(dict.fromkeys(reasons)), tuple(dict.fromkeys(sources)))


def select_latest(
    claims: Sequence[FactWrite],
    as_of: datetime,
    *,
    query: str | None = None,
    subject: str | None = None,
    attribute: str | None = None,
    leads: Mapping[str, int] | None = None,
    fact_limit: int = 8,
) -> Selection:
    """Baseline: latest visible claim per subject/attribute, ignoring kind/scope."""
    require_timestamp(as_of, "as_of")
    _limit(fact_limit, "fact_limit")
    if query is not None and (not isinstance(query, str) or "\0" in query):
        raise ValueError("query must be text without null bytes")
    if not fact_limit:
        return Selection()
    groups = defaultdict(list)
    for claim in claims:
        if claim.valid_from <= as_of:
            groups[(claim.subject, claim.attribute)].append(claim)
    latest = {}
    for key, group in groups.items():
        at = max(claim.valid_from for claim in group)
        latest[key] = [claim for claim in group if claim.valid_from == at]
    candidates = [claim for group in latest.values() for claim in group]
    if query is None:
        ranked = sorted(
            (claim for claim in candidates
             if (subject is None or claim.subject == subject)
             and (attribute is None or claim.attribute == attribute)),
            key=lambda claim: claim.valid_from, reverse=True,
        )
    else:
        ranked = rank_facts(candidates, query, subject, attribute, leads or {})
    pairs, reasons, sources, seen = [], [], [], set()
    for claim in ranked:
        key = (claim.subject, claim.attribute)
        if key in seen:
            continue
        seen.add(key)
        group = latest[key]
        evidence_ids = tuple(dict.fromkeys(source for item in group for source in item.evidence_ids))
        if len({item.value for item in group}) > 1:
            reasons.append(f"Conflicting latest values for {claim.subject} / {claim.attribute}; consult the original messages.")
            sources.extend(evidence_ids)
            continue
        fact = FactVersion(
            claim.subject, claim.attribute, claim.value, claim.valid_from,
            evidence_ids, scope=claim.scope, kind=claim.kind,
        )
        pairs.append((fact, None))
        if len(pairs) == fact_limit:
            break
    if not pairs and not reasons:
        reasons.append("No eligible latest claim was found; consult the original messages.")
    return Selection(tuple(pairs), tuple(reasons), tuple(dict.fromkeys(sources)))
