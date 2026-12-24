"""Write working memory as the text an answering model reads."""

from collections.abc import Mapping, Sequence
from datetime import datetime

from .models import Event, Evidence, FactWrite, Policy, Recall


def _pairs(values: Mapping[str, str]) -> str:
    return ", ".join(f"{key}={value}" for key, value in sorted(values.items()))


def _when(moment: datetime) -> str:
    return moment.isoformat(timespec="minutes")


def _sources(evidence_ids: Sequence[str]) -> str:
    return "sources: " + ", ".join(evidence_ids)


def fact_line(fact: FactWrite) -> str:
    period = f"since {_when(fact.valid_from)}"
    ended = getattr(fact, "valid_to", None)
    if ended is not None:
        period += f" until {_when(ended)}"
    situation = f" [{_pairs(fact.scope)}]" if fact.scope else ""
    return (
        f"{fact.subject} | {fact.attribute} ({fact.kind}){situation}: {fact.value}"
        f" ({period}; {_sources(fact.evidence_ids)})"
    )


def policy_line(policy: Policy) -> str:
    text = f"[{policy.id}] {policy.kind} for {policy.goal}"
    if policy.conditions:
        text += f" when {_pairs(policy.conditions)}"
    text += ": " + " ".join(f"{number}. {step}" for number, step in enumerate(policy.steps, 1))
    if policy.recovery:
        text += " If it fails: " + " ".join(policy.recovery)
    return f"{text} ({_sources(policy.evidence_ids)})"


def event_line(event: Event) -> str:
    when = _when(event.occurred_at) if event.occurred_at else f"noted {_when(event.recorded_at)}"
    text = f"[{event.id}] {when} {event.subject}: {event.summary}"
    if event.actions:
        text += " Actions: " + "; ".join(event.actions) + "."
    if event.outcome:
        text += f" Result: {event.outcome}"
    if event.context:
        text += f" [{_pairs(event.context)}]"
    return f"{text} ({_sources(event.evidence_ids)})"


def evidence_line(item: Evidence) -> str:
    when = _when(item.recorded_at)
    if item.occurred_at is not None:
        when += f" (about {_when(item.occurred_at)})"
    return f"[{item.id}] session {item.session_id} turn {item.turn_id}, {when}, {item.role}: {item.text}"


# Listed by priority. A token budget is spent in this order.
SECTIONS = (
    ("facts", "Knowledge that applies now", fact_line),
    ("history", "Earlier versions", fact_line),
    ("policies", "Procedures that have worked", policy_line),
    ("candidates", "Untested procedures", policy_line),
    ("events", "Related events", event_line),
    ("evidence", "Source excerpts", evidence_line),
)


def render(recall: Recall) -> str:
    """Lay out the recalled records under one heading per kind.

    Every record names the source excerpts it rests on by their bracketed IDs.
    """
    if recall.bundles is not None:
        return _render_bundles(recall)
    parts = []
    for name, heading, line in SECTIONS:
        records = getattr(recall, name)
        if records:
            parts.append("\n".join([f"{heading}:", *(f"- {line(item)}" for item in records)]))
    return "\n\n".join(parts)


def _render_bundles(recall: Recall) -> str:
    """Keep each selected version next to its proof, printing each turn once."""
    parts, shown = [], set()

    def sources(items: Sequence[Evidence]) -> list[str]:
        lines = []
        for item in items:
            if item.id not in shown:
                shown.add(item.id)
                lines.append(f"- {evidence_line(item)}")
        return lines

    lines = []
    for bundle in recall.bundles:
        lines.append(f"- Selected version: {fact_line(bundle.current)}")
        if bundle.prior is not None:
            lines.append(f"- Earlier version: {fact_line(bundle.prior)}")
        lines.extend(sources((*bundle.evidence, *bundle.prior_evidence)))
    if lines:
        parts.append("Knowledge with supporting evidence:\n" + "\n".join(lines))
    for name, heading, line in SECTIONS:
        if name not in ("policies", "candidates", "events"):
            continue
        records = getattr(recall, name)
        if records:
            parts.append("\n".join([f"{heading}:", *(f"- {line(item)}" for item in records)]))
    if any(group.source_ids for group in recall.evidence_groups):
        parts.append("Candidate sources by requested event or object:\n" + "\n".join(
            f"- {group.anchor}: {', '.join(group.source_ids) or 'no retained candidate'}"
            for group in recall.evidence_groups
        ))
    raw_ids = {item.id for item in recall.raw_evidence}
    lines = sources(tuple(item for item in recall.evidence if item.id not in raw_ids))
    if lines:
        parts.append("Sources for procedures and events:\n" + "\n".join(lines))
    if recall.unsupported:
        parts.append("Uncertainty to check against the original turns:\n" + "\n".join(
            f"- {reason}" for reason in recall.unsupported
        ))
    lines = sources(recall.raw_evidence)
    if lines:
        parts.append("Original conversation turns:\n" + "\n".join(lines))
    return "\n\n".join(parts)
