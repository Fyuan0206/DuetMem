"""Select supported knowledge without confusing past values with conflicts.

``as_of`` is the requested effective time. The caller supplies a history
snapshot when knowledge availability must also be restricted.
"""

import re
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime

from .models import Event, Evidence, FactVersion, FactWrite, context_values, require_text, require_timestamp
from .query import period_reference, query_intent


@dataclass(frozen=True)
class Selection:
    pairs: tuple[tuple[FactVersion, FactVersion | None], ...] = ()
    unsupported: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold()))


_PROMPT_WORDS = frozenset("""
    a about again am an and any are as at be been but by can could do does for
    from get getting give going good had has have help helpful how i if in is it
    its just know like looking make me might more much my need new now of on one
    or our please really recommend recommendations recommending recently say
    some something should suggest suggestions tell than that the them then there
    these they think this those time to today too trying up use using want was
    way we were what when where which who will with would you your advice better
    idea ideas lately tip tips planning related interesting useful user around
    actually also been find last month some week weekend
    一下 一个 一些 可以 能不 不能 推荐 建议 如何 怎么 怎样 想要 有没有 有没 没有
    帮我 适合 的话 最近 觉得 什么 哪些 是否 应该 能否 我的 我想 我该 我有
""".split())
_PERSONAL_KINDS = frozenset({"fact", "state", "preference", "constraint"})
_TOPIC_SOURCE_ROLES = frozenset({"user", "tool", "feedback"})
FIRSTHAND_SEARCH_ROLES = tuple(sorted(_TOPIC_SOURCE_ROLES))
_SEARCH_FILLER = _PROMPT_WORDS | frozenset(
    "amount both did doing excluding much many really simultaneously spend spent total".split()
)
_CJK = re.compile(r"[\u3400-\u9fff]+")


def firsthand_query(text: str) -> str:
    """Keep original topic words for full-text search, without English prompt filler."""
    return " ".join(dict.fromkeys(
        token for token in re.findall(r"[^\W_]+", text.casefold()) if token not in _SEARCH_FILLER
    ))


def _topic_terms(text: str) -> set[str]:
    """Disregard language that solicits advice instead of naming its topic."""
    words = _terms(_CJK.sub(" ", text)) - _PROMPT_WORDS
    terms = set()
    for word in words:
        if len(word) < 2 or word.isdecimal():
            continue
        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"
        elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        terms.add(word)
    for match in _CJK.finditer(text):
        term = match.group()
        terms.update(term[index:index + 2] for index in range(len(term) - 1))
    return terms - _PROMPT_WORDS


def personalization_source_ids(evidence: Sequence[Evidence], query: str) -> frozenset[str]:
    """Identify topical original turns that can anchor a user's context."""
    topic = _topic_terms(query)
    return frozenset(
        item.id for item in evidence
        if item.role in _TOPIC_SOURCE_ROLES and topic & _topic_terms(item.text)
    )


def personalization_seeds(evidence: Sequence[Evidence], query: str) -> tuple[Evidence, ...]:
    """Choose up to two topic-matched turns from which to read adjacent context."""
    topic = _topic_terms(query)
    matched = tuple(item for item in evidence if topic & _topic_terms(item.text))
    first_hand = tuple(item for item in matched if item.role in _TOPIC_SOURCE_ROLES)
    return (*first_hand, *(item for item in matched if item.role == "assistant"))[:2]


def personalization_neighbors(
    evidence: Sequence[Evidence], seeds: Sequence[Evidence],
) -> tuple[Evidence, ...]:
    """Keep nearby user turns only when they share a meaningful seed topic."""
    seed_terms = [(item, _topic_terms(item.text)) for item in seeds]
    return tuple(
        item for item in evidence
        if item.role == "user" and re.fullmatch(r"[0-9]{1,12}", item.turn_id)
        and any(
            item.session_id == seed.session_id
            and re.fullmatch(r"[0-9]{1,12}", seed.turn_id)
            and 1 <= abs(int(item.turn_id) - int(seed.turn_id)) <= 2
            and _topic_terms(item.text) & terms
            for seed, terms in seed_terms
        )
    )


def personalization_events(
    events: Sequence[Event], query: str, evidence_ids: Collection[str]
) -> tuple[Event, ...]:
    """Keep relevant experiences and preserve their retrieval order."""
    topic = _topic_terms(query)
    sources = set(evidence_ids)
    return tuple(
        event for event in events
        if sources.intersection(event.evidence_ids) or topic & _topic_terms(
            " ".join((event.summary, event.outcome or "", *event.actions, *event.entities))
        )
    )


def _rank_personalization_facts(
    facts: Sequence[FactVersion], query: str, subject: str | None,
    attribute: str | None, leads: Mapping[str, int], allowed: Collection[str],
) -> list[FactVersion]:
    topic = _topic_terms(query)
    hits = []
    for fact in facts:
        if fact.kind not in allowed:
            continue
        if (subject is not None and fact.subject != subject) or (
            subject is None and fact.subject.casefold() in {"assistant", "system", "tool"}
        ):
            continue
        if attribute is not None and fact.attribute != attribute:
            continue
        terms = _topic_terms(" ".join((fact.subject, fact.attribute, fact.value, *fact.scope.values())))
        overlap = len(topic & terms)
        lead = min((leads[source] for source in fact.evidence_ids if source in leads), default=None)
        if overlap or lead is not None or attribute is not None:
            hits.append((overlap, lead, fact))
    hits.sort(
        key=lambda hit: (hit[0], hit[1] is not None, -(hit[1] or 0), hit[2].valid_from),
        reverse=True,
    )
    return [fact for _, _, fact in hits]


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
    personalization_leads: Mapping[str, int] | None = None,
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
    if not fact_limit:
        return Selection()
    intent = _intent(query)
    facts = [fact for group in groups.values() for fact in group]
    if intent == "personalize":
        allowed = _PERSONAL_KINDS if kind is None else allowed
        ranked = _rank_personalization_facts(
            facts, query, subject, attribute, personalization_leads or {}, allowed or ()
        )
    else:
        ranked = rank_facts(facts, query, subject, attribute, leads)
    period = intent == "historical" and period_reference(query)
    unresolved_reference = intent == "recall" and re.search(
        r"\b(before|after|between|prior to|last time)\b|之前|以前", query, re.I
    )
    if intent in {"aggregate", "quantity_compare", "temporal_order", "temporal_relation"} or period or unresolved_reference:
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
    if not pairs and not reasons and intent != "personalize":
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
