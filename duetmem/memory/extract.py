"""Turn conversation segments into events, knowledge and procedures with a language model."""

import json
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, tzinfo

from .models import (
    Event,
    Evidence,
    FactRequirement,
    FactWrite,
    Observation,
    Outcome,
    Policy,
    Refusal,
    require_text,
)


_FIRSTHAND_ROLES = {"user", "tool", "feedback"}
_MALFORMED = (ValueError, TypeError)

_INSTRUCTIONS = """\
Reply with one JSON object and nothing else:
{
  "events": [
    {"ref": "e1", "kind": "interaction" or "task", "subject": "user", "summary": "...",
     "outcome": "..." or null, "actions": ["..."], "occurred_at": "YYYY-MM-DD" or null,
     "context": {"project": "work"}, "entities": ["..."], "turns": [1, 2]}
  ],
  "claims": [
    {"event": "e1", "subject": "user", "attribute": "...", "value": "...",
     "kind": "fact" | "state" | "goal" | "preference" | "constraint" | "schema",
     "source": "explicit" or "inferred", "scope": {}, "valid_from": "YYYY-MM-DD" or null,
     "turns": [1]}
  ],
  "procedures": []
}
Always include all three arrays, even when empty. Use empty lists when the segment adds nothing.
"turns" cites the displayed integer turn numbers, starting at 1. Do not use evidence IDs,
session turn IDs or numbers from earlier segments. Give every new event a distinct "ref";
claims and procedures may refer to that local ref or to an exact known event ID.

Events
- Report one event per distinct experience: something the user did or went through, a request
  together with the assistant's answer, or a task the assistant carried out. Skip small talk.
- When the segment retells an experience listed under known events, set "ref" to that event's
  id and give only "ref" and "turns". Do not describe it again.
- "occurred_at" is when it happened, resolved against the session date. Use null when the
  segment does not say.
- "context" names the situation in short key and value pairs. Reuse the keys and values of
  known knowledge. Use {} when no particular situation applies.
- "entities" lists the named people, places, organizations, products and tools involved.
- Use kind "task" when the assistant did or recommended something toward a goal. List what it
  did in "actions" and put the result or the user's reaction in "outcome".

Claims
- A claim is knowledge worth keeping about the user or the world. "state" changes over time.
  "goal" is a plan or target that has not happened yet, never a state. "preference" can be
  traded off and "constraint" must be met. "schema" is what usually happens in a kind of
  situation.
- When a claim concerns something in known knowledge or the unconfirmed hypotheses, reuse that
  exact subject and attribute so that the new value updates the old one. Otherwise choose a
  short, stable attribute name such as "5K best".
- "source" is "explicit" only when the user says it outright or a tool result shows it. Use
  "inferred" when you conclude it from behaviour, from a single occurrence, or from what the
  assistant said.
- "scope" is the situation in which the claim holds, written like "context". An inferred claim
  holds in the context of its event. Use {} only when it holds in general.
- "event" is the event the claim comes from. It may be the id of a known event.
- "valid_from" is when the value started to hold. Use null when the segment gives no time. The
  claim then takes the time of its event.
- Report each value once. When the segment gives several values that one attribute held at
  different times, such as an earlier record and a newer one, report every one of them as its
  own claim with the "valid_from" at which it started to hold.
"""

_PROCEDURE_SCHEMA = """\
  "procedures": [
    {"event": "e1", "policy": null, "kind": "strategy" or "skill", "goal": "...",
     "conditions": {}, "effects": {}, "steps": ["..."], "recovery": ["..."],
     "requires": {"subject": "user", "attribute": "...", "value": "...", "kind": "preference"}
       or null,
     "environment": {}, "result": "success" | "failure" | "unknown", "turns": [1, 2]}
  ]"""

_PROCEDURE_INSTRUCTIONS = """
Procedures
- Report a procedure when the segment shows a reusable way to act for this user. A "strategy"
  decides how to choose, rank, recommend or when to ask. A "skill" is a multi-step process.
- When the segment uses a known procedure, set "policy" to its id and give only "event",
  "result", "environment" and "turns".
- "goal" is a short label. Reuse the goal of a known procedure that serves the same purpose.
- "conditions" are features of a request that must hold for the procedure to apply. "effects"
  are what following it commits the answer to, such as {"tool": "Premiere Pro"}.
- "requires" is the piece of knowledge the procedure depends on, or null.
- "recovery" says what to do when a step fails. "environment" gives tool or software versions
  the segment states.
- "result" is "success" only when the user or a tool confirms that it worked, and "failure"
  when they say it did not. Otherwise use "unknown".
- A stated preference or constraint that should shape later answers deserves a strategy with
  result "unknown".
"""


@dataclass(frozen=True)
class Extraction:
    """What one pass over a segment adds.

    retold maps known events to the turns that retell them. reported maps each
    record's ID to its kind and to what the model wrote, for explaining a refusal.
    """

    events: tuple[Event, ...]
    retold: dict[str, tuple[str, ...]]
    observations: tuple[Observation, ...]
    policies: tuple[Policy, ...]
    outcomes: tuple[Outcome, ...]
    refused: tuple[Refusal, ...]
    reported: dict[str, tuple[str, dict]]


def segments(evidence: Sequence[Evidence], max_chars: int = 3000) -> list[tuple[Evidence, ...]]:
    """Split turns at session and turn boundaries into segments of about max_chars."""
    parts: list[list[Evidence]] = []
    size = 0
    for item in evidence:
        if not parts or parts[-1][-1].session_id != item.session_id or size + len(item.text) > max_chars:
            parts.append([])
            size = 0
        parts[-1].append(item)
        size += len(item.text)
    return [tuple(part) for part in parts]


def segment_id(segment: Sequence[Evidence]) -> str:
    return f"{segment[0].session_id}:{segment[0].turn_id}-{segment[-1].turn_id}"


def _pairs(values: Mapping[str, str]) -> str:
    return json.dumps(dict(sorted(values.items())), ensure_ascii=False)


def _claim_rows(claims: Sequence[FactWrite]) -> str:
    return "\n".join(
        f"- {claim.subject} | {claim.attribute} | {claim.kind} | {_pairs(claim.scope)} | {claim.value}"
        for claim in claims
    ) or "(none)"


def extraction_prompt(
    segment: Sequence[Evidence],
    events: Sequence[Event] = (),
    facts: Sequence[FactWrite] = (),
    hypotheses: Sequence[FactWrite] = (),
    policies: Sequence[Policy] = (),
    refused: Sequence[Refusal] = (),
    *,
    include_procedures: bool = True,
) -> str:
    """Ask for what the segment adds, showing related memory so that names are reused.

    With refused records from an earlier pass, ask only for their corrections.
    Knowledge-only extraction omits policy context and requires procedures=[].
    """
    if not segment:
        raise ValueError("extraction needs at least one evidence turn")
    if type(include_procedures) is not bool:
        raise ValueError("include_procedures must be a boolean")
    turns = "\n".join(
        f"[{number}] {item.role}: {item.text}" for number, item in enumerate(segment, 1)
    )
    known_events = "\n".join(
        f"- {event.id} | {(event.occurred_at or event.recorded_at).date()} | {event.summary}"
        for event in events
    ) or "(none)"
    policy_context = ""
    instructions = _INSTRUCTIONS
    if include_procedures:
        known_policies = "\n".join(
            f"- {policy.id} | {policy.kind} | {policy.goal} | {_pairs(policy.conditions)} | "
            + "; ".join(policy.steps)
            for policy in policies
        ) or "(none)"
        policy_context = f"\nKnown procedures (id | kind | goal | conditions | steps):\n{known_policies}\n"
        instructions = instructions.replace('  "procedures": []', _PROCEDURE_SCHEMA)
        instructions += _PROCEDURE_INSTRUCTIONS
    else:
        instructions += '\nExtract events and knowledge only. "procedures" must be []. Do not learn or update procedures.\n'
    repair = ""
    if refused:
        active = [item for item in refused if include_procedures or item.kind != "procedure"]
        rows = "\n".join(
            f"- {item.kind} | {json.dumps(item.record, ensure_ascii=False)} | {item.reason}"
            for item in active
        ) or "(none in this extraction mode; return three empty arrays)"
        repair = f"""
An earlier pass already stored what this segment adds, except for the records below, which were
refused (kind | record | reason):
{rows}
Report only corrected versions of these records, and leave out any that cannot be corrected.
Everything else is already stored and listed above as known.
"""
    return f"""\
You keep the long-term memory of an assistant that talks with the same user across many sessions.
Read one segment of a conversation and report what it adds to that memory.

Conversation segment, session {segment[0].session_id}, dated {segment[-1].recorded_at.isoformat()}:
{turns}

Known events (id | date | summary):
{known_events}

Known knowledge (subject | attribute | kind | scope | value):
{_claim_rows(facts)}

Unconfirmed hypotheses (subject | attribute | kind | scope | value):
{_claim_rows(hypotheses)}

{policy_context}
{instructions}{repair}"""


def _object(value) -> dict:
    if not isinstance(value, dict):
        raise ValueError("expected an object")
    return value


def _list(value) -> list:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("expected a list")
    return value


def _strings(value) -> tuple[str, ...]:
    return tuple(str(item) for item in _list(value))


def _mapping(value) -> dict[str, str]:
    return {str(key): str(item) for key, item in _object(value or {}).items()}


def _time(value, zone: tzinfo) -> datetime | None:
    """Read a stated time. Vague wording is left unknown instead of guessed."""
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return moment if moment.utcoffset() is not None else moment.replace(tzinfo=zone)


def _cited(item: dict, segment: Sequence[Evidence]) -> list[Evidence]:
    turns = []
    seen = set()
    for number in _list(item.get("turns")):
        if type(number) is not int or not 1 <= number <= len(segment):
            raise ValueError(f"unknown turn {number!r}")
        if number not in seen:
            seen.add(number)
            turns.append(segment[number - 1])
    if not turns:
        raise ValueError("cites no turn")
    return turns


def parse_extraction(
    reply: str,
    segment: Sequence[Evidence],
    known_events: Sequence[Event] = (),
    known_policies: Sequence[Policy] = (),
    number: int = 1,
    repairing: Sequence[Refusal] = (),
    *,
    include_procedures: bool = True,
) -> Extraction:
    """Read the model's reply for pass number into records.

    Malformed records are refused one by one. A pass that repairs refused
    records adds at most as many records of each kind as were refused, so that
    a reply repeating the whole segment cannot store it twice.

    Missing or non-array top-level fields reject the reply for retry. In
    knowledge-only mode procedures must be empty; earlier procedure refusals
    stay unresolved until a procedure-enabled repair pass.
    """
    if not isinstance(reply, str):
        raise ValueError("extraction reply must be text")
    if not segment:
        raise ValueError("extraction needs at least one evidence turn")
    if type(include_procedures) is not bool:
        raise ValueError("include_procedures must be a boolean")
    body = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL)
    start, end = body.find("{"), body.rfind("}")
    try:
        data = _object(json.loads(body[start:end + 1]))
        entries = {}
        for key in ("events", "claims", "procedures"):
            if key not in data or not isinstance(data[key], list):
                raise ValueError(f"{key} must be present as an array")
            entries[key] = data[key]
        if not include_procedures and entries["procedures"]:
            raise ValueError("procedures must be empty when include_procedures is False")
    except ValueError as problem:
        raise ValueError(f"The reply is not the requested JSON object: {problem}") from problem

    name = segment_id(segment)
    prefix = name if number == 1 else f"{name}~{number}"
    allowed = Counter(item.kind for item in repairing) if repairing else None
    if allowed is not None:
        entries["claims"] = entries["claims"][:allowed["claim"]]
        entries["procedures"] = entries["procedures"][:allowed["procedure"]]
    zone = segment[-1].recorded_at.tzinfo
    known = {event.id: event for event in known_events}
    policy_ids = {policy.id for policy in known_policies}
    events, observations, policies, outcomes, refused = [], [], [], [], []
    if not include_procedures:
        refused.extend(item for item in repairing if item.kind == "procedure")
    retold: dict[str, tuple[str, ...]] = {}
    experiences: dict[str, Event] = {}
    uncited_event_refs: set[str] = set()
    reported: dict[str, tuple[str, dict]] = {}

    def refuse(kind: str, entry, reason) -> None:
        record = entry if isinstance(entry, dict) else {"value": entry}
        refused.append(Refusal(name, kind, record, str(reason)))

    for position, entry in enumerate(entries["events"], 1):
        try:
            item = _object(entry)
            ref = item.get("ref")
            if ref is None:
                ref = f"e{position}"
            require_text(ref, "event ref")
            try:
                turns = _cited(item, segment)
            except ValueError:
                uncited_event_refs.add(ref)
                raise
            sources = tuple(turn.id for turn in turns)
            if ref in known:
                retold[ref] = tuple(dict.fromkeys((*retold.get(ref, ()), *sources)))
                experiences[ref] = known[ref]
                reported[ref] = ("event", item)
                continue
            if ref in experiences:
                raise ValueError(f"duplicate event reference {ref!r}")
            if allowed is not None and len(events) == allowed["event"]:
                continue
            event = Event(
                id=f"{prefix}/e{position}",
                subject=item.get("subject"),
                summary=item.get("summary"),
                recorded_at=max(turn.recorded_at for turn in turns),
                evidence_ids=sources,
                occurred_at=_time(item.get("occurred_at"), zone),
                context=_mapping(item.get("context")),
                outcome=item.get("outcome") or None,
                actions=_strings(item.get("actions")),
                entities=_strings(item.get("entities")),
                kind=item.get("kind") or "interaction",
            )
            events.append(event)
            experiences[ref] = event
            reported[event.id] = ("event", item)
        except _MALFORMED as problem:
            refuse("event", entry, problem)

    def experience(item: dict) -> Event | None:
        if item.get("event") is None:
            return None
        ref = item["event"]
        require_text(ref, "event reference")
        if ref not in experiences and ref not in known:
            raise ValueError(f"unknown event {ref!r}")
        return experiences.get(ref) or known[ref]

    for position, entry in enumerate(entries["claims"], 1):
        try:
            item = _object(entry)
            turns = _cited(item, segment)
            value = item.get("value")
            if type(value) in (int, float):
                value = str(value)
            said = max(turn.recorded_at for turn in turns)
            since = _time(item.get("valid_from"), zone)
            # Only the user, a tool or feedback can state something outright.
            firsthand = [turn for turn in turns if turn.role in _FIRSTHAND_ROLES]
            source = "explicit" if item.get("source") == "explicit" and firsthand else "inferred"
            try:
                origin = experience(item)
            except ValueError:
                ref = item.get("event")
                if (
                    not isinstance(ref, str) or ref not in uncited_event_refs
                    or source != "explicit" or since is None
                    or not isinstance(value, str) or not value.strip()
                ):
                    raise
                # A claim may stand on its own dated firsthand citation. Never
                # borrow a timestamp or support from the refused event.
                phrase = " ".join(value.casefold().split())
                quoted_value = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
                if not any(
                    since <= turn.recorded_at and quoted_value.search(" ".join(turn.text.casefold().split()))
                    for turn in firsthand
                ):
                    raise
                origin = None
            if since is None:
                # Knowledge drawn from an experience holds from when it happened, so a
                # retold experience does not displace what was learned after it.
                since = min(origin.occurred_at or origin.recorded_at, said) if origin else said
            claim = FactWrite(
                subject=item.get("subject"),
                attribute=item.get("attribute"),
                value=value,
                valid_from=since,
                evidence_ids=tuple(turn.id for turn in turns),
                scope=_mapping(item.get("scope")),
                kind=item.get("kind") or "fact",
            )
            identifier = f"{prefix}/c{position}"
            observations.append(
                Observation(identifier, origin.id if origin else identifier, claim, source)
            )
            reported[identifier] = ("claim", item)
        except _MALFORMED as problem:
            refuse("claim", entry, problem)

    for position, entry in enumerate(entries["procedures"], 1):
        try:
            item = _object(entry)
            turns = _cited(item, segment)
            origin = experience(item)
            policy_id = item.get("policy")
            if policy_id is not None:
                require_text(policy_id, "procedure reference")
            if policy_id is None:
                requirement = item.get("requires")
                policy = Policy(
                    id=f"{prefix}/p{position}",
                    goal=item.get("goal"),
                    steps=_strings(item.get("steps")),
                    evidence_ids=tuple(turn.id for turn in turns),
                    conditions=_mapping(item.get("conditions")),
                    effects=_mapping(item.get("effects")),
                    requires_fact=FactRequirement(**_mapping(requirement)) if requirement else None,
                    kind=item.get("kind") or "strategy",
                    recovery=_strings(item.get("recovery")),
                )
                policies.append(policy)
                policy_id = policy.id
                reported[policy_id] = ("procedure", item)
            elif policy_id not in policy_ids:
                raise ValueError(f"unknown procedure {policy_id!r}")
            if item.get("result") in ("success", "failure"):
                # The assistant's own account does not show that a procedure worked.
                witness = next(
                    (turn for turn in reversed(turns) if turn.role in _FIRSTHAND_ROLES), None
                )
                if witness is None:
                    refuse(
                        "procedure", item,
                        f"the result of procedure {policy_id} cites no user, tool or feedback turn",
                    )
                    continue
                # One turn witnesses one use, however often the segment is read.
                outcome = Outcome(
                    id=f"{policy_id}:{witness.id}",
                    policy_id=policy_id,
                    success=item["result"] == "success",
                    evidence_id=witness.id,
                    context=origin.context if origin else {},
                    environment=_mapping(item.get("environment")),
                )
                outcomes.append(outcome)
                reported[outcome.id] = ("procedure", item)
        except _MALFORMED as problem:
            refuse("procedure", entry, problem)

    return Extraction(
        tuple(events), retold, tuple(observations), tuple(policies), tuple(outcomes),
        tuple(refused), reported,
    )
