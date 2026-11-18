from collections import Counter, defaultdict
from collections.abc import Sequence

from .models import FactWrite, Observation, UpdateDecision


def target_scopes(observation: Observation, candidates: Sequence[Observation]) -> list[dict[str, str]]:
    """List the scopes this observation can change, narrowest first.

    Seen once, a new value is an exception in its own situation. Seen again in
    the same situation it becomes a branch there. Seen in another situation it
    may hold wherever the two situations agree, so that shared scope is also a
    target. A scope is therefore only widened by an experience outside it.
    """
    claim = observation.claim
    scopes = [claim.scope]
    for item in candidates:
        prior = item.claim
        if (
            item.source != "inferred" or item.event_id == observation.event_id
            or prior.key != claim.key or prior.value != claim.value
            or prior.valid_from > claim.valid_from
        ):
            continue
        shared = dict(claim.scope.items() & prior.scope.items())
        if shared not in scopes:
            scopes.append(shared)
    return sorted(scopes, key=len, reverse=True)


def decide_update(
    observation: Observation,
    current: FactWrite | None,
    candidates: Sequence[Observation],
    minimum_support: int,
) -> UpdateDecision:
    """Decide whether the observations justify a change in the claim's scope."""
    claim = observation.claim
    if current is not None and current.value == claim.value:
        sources = tuple(dict.fromkeys((*current.evidence_ids, *claim.evidence_ids)))
        return UpdateDecision("reinforced", 1, sources, current.valid_from, claim.scope)

    status = "confirmed" if current is None else "revised"
    if observation.source == "explicit":
        return UpdateDecision(status, 1, claim.evidence_ids, claim.valid_from, claim.scope)

    # Count experiences, not turns or paraphrases. Ambiguous events do not
    # support either side of the conflict.
    values_by_event: dict[str, set[str]] = defaultdict(set)
    in_this_scope = set()
    by_id = {item.id: item for item in candidates}
    by_id[observation.id] = observation
    eligible = []
    for item in by_id.values():
        prior = item.claim
        if item.source != "inferred" or prior.key != claim.key:
            continue
        if not claim.scope.items() <= prior.scope.items():
            continue
        if prior.valid_from > claim.valid_from:
            continue
        if current is not None and prior.valid_from <= current.valid_from:
            continue
        eligible.append(item)
        values_by_event[item.event_id].add(prior.value)
        if prior.scope == claim.scope:
            in_this_scope.add(item.event_id)

    settled = {
        event: next(iter(values)) for event, values in values_by_event.items() if len(values) == 1
    }
    support = sum(value == claim.value for value in settled.values())
    sources = tuple(dict.fromkeys(
        source
        for item in eligible
        if settled.get(item.event_id) == claim.value
        for source in item.claim.evidence_ids
    ))
    # An experience in a narrower situation supports this scope. A different
    # value seen there may be an exception or a branch, so it does not compete.
    competing = Counter(
        value for event, value in settled.items()
        if event in in_this_scope and value != claim.value
    )
    if support >= minimum_support and support > max(competing.values(), default=0):
        return UpdateDecision(status, support, sources, claim.valid_from, claim.scope)
    return UpdateDecision("pending", support, sources or claim.evidence_ids, scope=claim.scope)
