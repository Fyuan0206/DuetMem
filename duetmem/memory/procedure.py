from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .models import Outcome


@dataclass(frozen=True)
class Standing:
    status: str
    score: float
    verified_by: str | None = None


def assess(
    outcomes: Sequence[Outcome], environment: Mapping[str, str], failure_limit: int
) -> Standing:
    """Judge a policy from its uses, oldest first, in the current environment.

    A use counts when its environment does not contradict the current one, so
    a policy that worked with another tool version returns to candidate until
    it works again. Consecutive recent failures suspend it. A later success
    restores it.
    """
    relevant = [
        item for item in outcomes
        if all(environment.get(key, value) == value for key, value in item.environment.items())
    ]
    successes = [item for item in relevant if item.success]
    recent_failures = 0
    for item in reversed(relevant):
        if item.success:
            break
        recent_failures += 1
    # Smoothing keeps one lucky use from outranking a long record.
    score = (len(successes) + 1) / (len(relevant) + 2)
    if recent_failures >= failure_limit:
        return Standing("suspended", score)
    if successes:
        return Standing("active", score, successes[-1].evidence_id)
    return Standing("candidate", score)
