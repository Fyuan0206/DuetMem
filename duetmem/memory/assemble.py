"""Assemble supported knowledge and original turns within one rendered budget."""

from collections.abc import Callable, Mapping, Sequence
from itertools import product

from .models import Event, Evidence, EvidenceGroup, FactBundle, Policy, Recall, require_text
from .render import render


def _estimate_tokens(text: str) -> int:
    return -(-len(text.encode("utf-8")) // 4)


def _unique_evidence(items: Sequence[Evidence]) -> tuple[Evidence, ...]:
    found = {}
    for item in items:
        if not isinstance(item, Evidence):
            raise ValueError("sources must be Evidence records")
        if item.id in found and found[item.id] != item:
            raise ValueError(f"Conflicting evidence ID {item.id!r}")
        found[item.id] = item
    return tuple(found.values())


def _ranked_anchor_pairs(groups: Sequence[Sequence[Evidence]], *, prefer_distinct: bool) -> list[tuple[Evidence, Evidence]]:
    pairs = sorted(
        product(*(enumerate(group) for group in groups)),
        key=lambda pair: (
            prefer_distinct and pair[0][1].id == pair[1][1].id,
            pair[0][0] + pair[1][0],
            max(pair[0][0], pair[1][0]),
        ),
    )
    return [(first, second) for (_, first), (_, second) in pairs]


def assemble(
    bundles: Sequence[FactBundle],
    raw_evidence: Sequence[Evidence],
    *,
    policies: Sequence[Policy] = (),
    candidates: Sequence[Policy] = (),
    events: Sequence[Event] = (),
    related_evidence: Sequence[Evidence] = (),
    policy_evidence: Mapping[str, Sequence[Evidence]] | None = None,
    unsupported: Sequence[str] = (),
    token_budget: int | None = None,
    count_tokens: Callable[[str], int] = _estimate_tokens,
    raw_first: int = 0,
    anchor_groups: Sequence[Sequence[Evidence]] = (),
    anchor_labels: Sequence[str] = (),
    prefer_distinct_anchors: bool = False,
) -> Recall:
    """Keep complete bundles, compatible records with sources, then raw turns.

    Only raw_evidence is an independent fallback pool. related_evidence is
    used solely for the sources of retained events and procedures. Optional
    policy_evidence supplies the dynamically checked fact and validation
    sources for each policy ID; those sources travel with that policy and
    replace its original validated_by source as the current validation.

    dropped counts rejected budget units: one bundle, procedure, event,
    independent original turn, or uncertainty message. Evidence shared by
    units is rendered and counted once.
    """
    if token_budget is not None and (type(token_budget) is not int or token_budget < 0):
        raise ValueError("token_budget must be a non-negative integer")
    if type(raw_first) is not int or raw_first < 0:
        raise ValueError("raw_first must be a non-negative integer")
    if anchor_labels and len(anchor_labels) != len(anchor_groups):
        raise ValueError("Each labeled anchor must have a candidate group")
    bundle_pool = tuple(bundles)
    raw_pool = _unique_evidence(tuple(raw_evidence))
    extra_policy_sources = {
        key: _unique_evidence(tuple(value)) for key, value in (policy_evidence or {}).items()
    }
    all_sources = _unique_evidence((
        *raw_pool, *related_evidence,
        *(item for bundle in bundle_pool for item in (*bundle.evidence, *bundle.prior_evidence)),
        *(item for sources in extra_policy_sources.values() for item in sources),
    ))
    source_by_id = {item.id: item for item in all_sources}
    notes = list(dict.fromkeys(unsupported))
    for note in notes:
        require_text(note, "unsupported reason")

    kept_bundles, kept_policies, kept_candidates, kept_events = [], [], [], []
    kept_raw, supplementary, kept_notes = [], [], []
    dropped = 0

    def result(**overrides) -> Recall:
        selected = overrides.get("bundles", kept_bundles)
        originals = overrides.get("raw_evidence", kept_raw)
        supplement = overrides.get("supplementary", supplementary)
        history = []
        for bundle in selected:
            if bundle.prior is not None and bundle.prior not in history:
                history.append(bundle.prior)
        sources = _unique_evidence((
            *(item for bundle in selected for item in (*bundle.evidence, *bundle.prior_evidence)),
            *supplement, *originals,
        ))
        retained_ids = {item.id for item in sources}
        return Recall(
            facts=tuple(bundle.current for bundle in selected),
            policies=tuple(overrides.get("policies", kept_policies)),
            evidence=sources,
            events=tuple(overrides.get("events", kept_events)),
            history=tuple(history),
            candidates=tuple(overrides.get("candidates", kept_candidates)),
            dropped=dropped,
            bundles=tuple(selected),
            raw_evidence=tuple(originals),
            unsupported=tuple(overrides.get("unsupported", kept_notes)),
            evidence_groups=tuple(
                EvidenceGroup(label, tuple(dict.fromkeys(item.id for item in group if item.id in retained_ids)))
                for label, group in zip(anchor_labels, anchor_groups)
            ),
        )

    def fits(**overrides) -> bool:
        return token_budget is None or count_tokens(render(result(**overrides))) <= token_budget

    # Try the best fitting pair before committing to a single long excerpt.
    # The same turn may appear in both ranked lists and is charged once.
    if len(anchor_groups) == 2 and all(anchor_groups):
        raw_by_id = {item.id: item for item in raw_pool}
        groups = [
            [raw_by_id[item.id] for item in group if item.id in raw_by_id]
            for group in anchor_groups
        ]
        for first, second in _ranked_anchor_pairs(groups, prefer_distinct=prefer_distinct_anchors):
            originals = _unique_evidence((first, second))
            if fits(raw_evidence=originals):
                kept_raw.extend(originals)
                break

    # Preserve leading whole turns before structured records compete for space.
    reserved = {item.id for item in kept_raw}
    remaining = tuple(item for item in raw_pool if item.id not in reserved)
    lead_count = max(0, raw_first - len(kept_raw))
    for item in remaining[:lead_count]:
        if fits(raw_evidence=[*kept_raw, item]):
            kept_raw.append(item)
        else:
            dropped += 1

    for bundle in bundle_pool:
        current_ids = {item.id for item in bundle.evidence}
        prior_ids = {item.id for item in bundle.prior_evidence}
        if (
            not set(bundle.current.evidence_ids) <= current_ids
            or (bundle.prior is not None and not set(bundle.prior.evidence_ids) <= prior_ids)
        ):
            dropped += 1
            reason = f"Insufficient source evidence for {bundle.current.subject} | {bundle.current.attribute}."
            if reason not in notes:
                notes.append(reason)
            continue
        if bundle in kept_bundles:
            continue
        if fits(bundles=[*kept_bundles, bundle]):
            kept_bundles.append(bundle)
        else:
            dropped += 1

    for name, pool, kept in (
        ("policies", policies, kept_policies),
        ("candidates", candidates, kept_candidates),
        ("events", events, kept_events),
    ):
        for item in pool:
            if item in kept:
                continue
            required = list(item.evidence_ids)
            dynamic = ()
            if isinstance(item, Policy):
                if item.validated_by is not None and item.id not in extra_policy_sources:
                    required.append(item.validated_by)
                dynamic = extra_policy_sources.get(item.id, ())
            if any(item_id not in source_by_id for item_id in required):
                dropped += 1
                continue
            sources = _unique_evidence((*(source_by_id[item_id] for item_id in required), *dynamic))
            added = _unique_evidence((*supplementary, *sources))
            if fits(**{name: [*kept, item], "supplementary": added}):
                kept.append(item)
                supplementary[:] = added
            else:
                dropped += 1

    # Try to show the uncertainty alongside an original turn. If that pair
    # does not fit, preserve the turn first and retry the messages afterwards.
    for item in remaining[lead_count:]:
        proposed_raw = [*kept_raw, item]
        if not kept_notes and notes and fits(raw_evidence=proposed_raw, unsupported=notes):
            kept_raw.append(item)
            kept_notes[:] = notes
        elif fits(raw_evidence=proposed_raw):
            kept_raw.append(item)
        else:
            dropped += 1
    for note in notes:
        if note in kept_notes:
            continue
        if fits(unsupported=[*kept_notes, note]):
            kept_notes.append(note)
        else:
            dropped += 1
    return result()
