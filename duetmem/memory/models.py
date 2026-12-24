from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable, Mapping


_ROLES = {"user", "assistant", "tool", "feedback", "system"}
# A goal is a plan or target that has not happened. Keeping it apart from state
# stops a target time from being read as an achieved one.
_FACT_KINDS = {"fact", "state", "goal", "preference", "constraint", "schema"}
_EVENT_KINDS = {"interaction", "task"}
_POLICY_KINDS = {"strategy", "skill"}


def require_text(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{name} must be non-empty text without null bytes")


def require_timestamp(value: datetime, name: str) -> None:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")


def context_values(values: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(values, Mapping):
        raise ValueError("context must map field names to text values")
    for key, value in values.items():
        require_text(key, "context key")
        require_text(value, f"context value for {key}")
    return dict(values)


def _text_tuple(values: Iterable[str], name: str, *, empty: bool = False) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, Iterable):
        raise ValueError(f"{name} must be a sequence of strings")
    items = tuple(values)
    if not items and not empty:
        raise ValueError(f"{name} must not be empty")
    for item in items:
        require_text(item, name)
    return items


def _validate_fact(subject: str, attribute: str, value: str, kind: str) -> None:
    require_text(subject, "subject")
    require_text(attribute, "attribute")
    require_text(value, "value")
    require_text(kind, "kind")
    if kind not in _FACT_KINDS:
        raise ValueError(f"unknown fact kind: {kind}")


@dataclass(frozen=True)
class Evidence:
    id: str
    session_id: str
    turn_id: str
    role: str
    text: str
    recorded_at: datetime
    occurred_at: datetime | None = None

    def __post_init__(self) -> None:
        require_text(self.id, "evidence id")
        require_text(self.session_id, "session_id")
        require_text(self.turn_id, "turn_id")
        require_text(self.role, "role")
        require_text(self.text, "evidence text")
        if self.role not in _ROLES:
            raise ValueError(f"unknown evidence role: {self.role}")
        require_timestamp(self.recorded_at, "recorded_at")
        if self.occurred_at is not None:
            require_timestamp(self.occurred_at, "occurred_at")


@dataclass(frozen=True)
class Event:
    """One experience: what happened to whom, in which situation, with what result."""

    id: str
    subject: str
    summary: str
    recorded_at: datetime
    evidence_ids: tuple[str, ...]
    occurred_at: datetime | None = None
    context: dict[str, str] = field(default_factory=dict)
    outcome: str | None = None
    actions: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    kind: str = "interaction"

    def __post_init__(self) -> None:
        require_text(self.id, "event id")
        require_text(self.subject, "subject")
        require_text(self.summary, "summary")
        # recorded_at is when the system learned of the event. occurred_at
        # stays empty while the time it happened is unknown.
        require_timestamp(self.recorded_at, "recorded_at")
        if self.occurred_at is not None:
            require_timestamp(self.occurred_at, "occurred_at")
        if self.outcome is not None:
            require_text(self.outcome, "outcome")
        if self.kind not in _EVENT_KINDS:
            raise ValueError(f"unknown event kind: {self.kind}")
        sources = _text_tuple(self.evidence_ids, "evidence_ids")
        object.__setattr__(self, "evidence_ids", tuple(dict.fromkeys(sources)))
        object.__setattr__(self, "context", context_values(self.context))
        object.__setattr__(self, "actions", _text_tuple(self.actions, "actions", empty=True))
        names = _text_tuple(self.entities, "entities", empty=True)
        object.__setattr__(self, "entities", tuple(dict.fromkeys(names)))


@dataclass(frozen=True)
class FactWrite:
    subject: str
    attribute: str
    value: str
    valid_from: datetime
    evidence_ids: tuple[str, ...]
    scope: dict[str, str] = field(default_factory=dict)
    kind: str = "fact"

    def __post_init__(self) -> None:
        _validate_fact(self.subject, self.attribute, self.value, self.kind)
        require_timestamp(self.valid_from, "valid_from")
        sources = _text_tuple(self.evidence_ids, "evidence_ids")
        object.__setattr__(self, "evidence_ids", tuple(dict.fromkeys(sources)))
        object.__setattr__(self, "scope", context_values(self.scope))

    @property
    def key(self) -> tuple[str, str, str]:
        return self.subject, self.attribute, self.kind


@dataclass(frozen=True)
class FactVersion(FactWrite):
    valid_to: datetime | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.valid_to is not None:
            require_timestamp(self.valid_to, "valid_to")
            if self.valid_to <= self.valid_from:
                raise ValueError("valid_to must be later than valid_from")


@dataclass(frozen=True)
class FactBundle:
    """A selected version and all the source turns needed to present it.

    Missing sources are permitted here so the assembler can reject the whole
    bundle and fall back to the supplied original turns. A prior version is
    part of the same budget unit, never a second, independently clipped item.
    """

    current: FactVersion
    evidence: tuple[Evidence, ...]
    prior: FactVersion | None = None
    prior_evidence: tuple[Evidence, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.current, FactVersion):
            raise ValueError("bundle current must be a FactVersion")
        if self.prior is not None:
            if not isinstance(self.prior, FactVersion):
                raise ValueError("bundle prior must be a FactVersion")
            if self.prior.key != self.current.key or self.prior.scope != self.current.scope:
                raise ValueError("bundle prior must describe the same knowledge and scope")
            if self.prior.valid_from >= self.current.valid_from:
                raise ValueError("bundle prior must precede the selected version")
        elif self.prior_evidence:
            raise ValueError("prior_evidence requires a prior version")

        for name, fact in (("evidence", self.current), ("prior_evidence", self.prior)):
            sources = {}
            for item in getattr(self, name):
                if not isinstance(item, Evidence):
                    raise ValueError("bundle sources must be Evidence records")
                if item.id in sources and sources[item.id] != item:
                    raise ValueError(f"Conflicting evidence ID {item.id!r}")
                sources[item.id] = item
            ordered = tuple(sources[item_id] for item_id in fact.evidence_ids if item_id in sources) if fact else ()
            object.__setattr__(self, name, ordered)


@dataclass(frozen=True)
class Observation:
    """A structured claim and the independent experience it comes from."""

    id: str
    event_id: str
    claim: FactWrite
    source: str = "inferred"

    def __post_init__(self) -> None:
        require_text(self.id, "observation id")
        require_text(self.event_id, "event_id")
        if type(self.claim) is not FactWrite:
            raise ValueError("claim must be a FactWrite")
        if self.source not in ("explicit", "inferred"):
            raise ValueError("source must be explicit or inferred")


@dataclass(frozen=True)
class UpdateDecision:
    status: str
    support: int
    evidence_ids: tuple[str, ...]
    valid_from: datetime | None = None
    scope: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Refusal:
    """A record the extractor reported that could not be stored, and why."""

    segment: str
    kind: str
    record: dict
    reason: str


@dataclass(frozen=True)
class Ingested:
    """Segments read in this call, their update decisions and the records still refused."""

    segments: int
    decisions: tuple[UpdateDecision, ...]
    refused: tuple[Refusal, ...]


@dataclass(frozen=True)
class FactRequirement:
    subject: str
    attribute: str
    value: str
    kind: str = "preference"

    def __post_init__(self) -> None:
        _validate_fact(self.subject, self.attribute, self.value, self.kind)

    @property
    def key(self) -> tuple[str, str, str]:
        return self.subject, self.attribute, self.kind


@dataclass(frozen=True)
class Policy:
    id: str
    goal: str
    steps: tuple[str, ...]
    evidence_ids: tuple[str, ...]
    conditions: dict[str, str] = field(default_factory=dict)
    effects: dict[str, str] = field(default_factory=dict)
    requires_fact: FactRequirement | None = None
    validated_by: str | None = None
    kind: str = "strategy"
    recovery: tuple[str, ...] = ()
    supersedes: str | None = None

    def __post_init__(self) -> None:
        require_text(self.id, "policy id")
        require_text(self.goal, "goal")
        if self.kind not in _POLICY_KINDS:
            raise ValueError(f"unknown policy kind: {self.kind}")
        object.__setattr__(self, "recovery", _text_tuple(self.recovery, "recovery", empty=True))
        if self.supersedes is not None:
            require_text(self.supersedes, "supersedes")
            if self.supersedes == self.id:
                raise ValueError("a policy cannot supersede itself")
        object.__setattr__(self, "steps", _text_tuple(self.steps, "steps"))
        sources = _text_tuple(self.evidence_ids, "evidence_ids")
        object.__setattr__(self, "evidence_ids", tuple(dict.fromkeys(sources)))
        object.__setattr__(self, "conditions", context_values(self.conditions))
        object.__setattr__(self, "effects", context_values(self.effects))
        if self.requires_fact is not None and not isinstance(self.requires_fact, FactRequirement):
            raise ValueError("requires_fact must be a FactRequirement")
        if self.validated_by is not None:
            require_text(self.validated_by, "validated_by")


@dataclass(frozen=True)
class Outcome:
    """One use of a policy, the environment it ran in and whether it worked."""

    id: str
    policy_id: str
    success: bool
    evidence_id: str
    context: dict[str, str] = field(default_factory=dict)
    environment: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        require_text(self.id, "outcome id")
        require_text(self.policy_id, "policy_id")
        require_text(self.evidence_id, "evidence_id")
        if type(self.success) is not bool:
            raise ValueError("success must be a boolean")
        object.__setattr__(self, "context", context_values(self.context))
        object.__setattr__(self, "environment", context_values(self.environment))


@dataclass(frozen=True)
class EvidenceGroup:
    """Retained candidate sources for one event or object named by the query."""

    anchor: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class Recall:
    """Working memory for one request.

    policies have worked in this environment. candidates match the request but
    still await a successful use. history holds the versions that returned
    facts replaced. dropped counts records the token budget left out.
    """

    facts: tuple[FactVersion, ...]
    policies: tuple[Policy, ...]
    evidence: tuple[Evidence, ...]
    events: tuple[Event, ...] = ()
    history: tuple[FactVersion, ...] = ()
    candidates: tuple[Policy, ...] = ()
    dropped: int = 0
    # None preserves the historical construction and rendering contract.
    bundles: tuple[FactBundle, ...] | None = None
    raw_evidence: tuple[Evidence, ...] = ()
    unsupported: tuple[str, ...] = ()
    evidence_groups: tuple[EvidenceGroup, ...] = ()
