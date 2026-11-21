import re
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
from importlib.resources import files
from math import hypot, isfinite

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from ..memory.extract import Extraction
from ..memory.models import (
    Event,
    Evidence,
    FactRequirement,
    FactVersion,
    FactWrite,
    Observation,
    Outcome,
    Policy,
    Refusal,
    UpdateDecision,
    require_text,
)
from ..memory.revision import decide_update, target_scopes


_EVIDENCE_FIELDS = "id, session_id, turn_id, role, text, recorded_at, occurred_at"
_CLAIM_FIELDS = "subject, attribute, value, kind, scope, valid_from, evidence_ids"
_EVENT_FIELDS = (
    "id, subject, summary, recorded_at, evidence_ids, occurred_at, context, outcome, actions,"
    " entities, kind"
)
_POLICY_FIELDS = (
    "id, goal, steps, evidence_ids, conditions, effects, requires_fact, validated_by, kind,"
    " recovery, supersedes"
)
_VECTOR_DIMENSIONS = 384
# Only these can report what the user said or what actually happened.
_FIRSTHAND_ROLES = {"user", "tool", "feedback"}
ROUTES = frozenset({"keyword", "vector", "entity", "time"})


def _merged_sources(added: str) -> str:
    return f"""ARRAY(
                    SELECT item_id
                    FROM unnest(stored.evidence_ids || {added})
                        WITH ORDINALITY AS source(item_id, position)
                    GROUP BY item_id
                    ORDER BY min(position)
                )"""


def _any_word(query: str) -> str:
    words = dict.fromkeys(re.findall(r"[^\W_]+", query.casefold()))
    # Natural-language questions rarely share every word with the evidence.
    return " OR ".join(f'"{word}"' for word in words)


def _scope_key(scope: Mapping[str, str]) -> tuple:
    return tuple(sorted(scope.items()))


def _vector_literal(embedding: Sequence[float] | None) -> str | None:
    if embedding is None:
        return None
    try:
        values = [float(value) for value in embedding]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Embedding must contain numeric values") from exc
    if len(values) != _VECTOR_DIMENSIONS or not all(isfinite(value) for value in values):
        raise ValueError(f"Embedding must contain {_VECTOR_DIMENSIONS} finite values")
    scale = max(map(abs, values))
    if scale == 0:
        raise ValueError("Cosine retrieval requires a nonzero embedding")
    # Normalization preserves cosine order and avoids float32 overflow in pgvector.
    scaled = [value / scale for value in values]
    norm = hypot(*scaled)
    return str([value / norm for value in scaled])


def _read_claim(row) -> FactWrite:
    return FactWrite(
        subject=row["subject"],
        attribute=row["attribute"],
        value=row["value"],
        valid_from=row["valid_from"],
        evidence_ids=tuple(row["evidence_ids"]),
        scope=row["scope"],
        kind=row["kind"],
    )


def _read_event(row) -> Event:
    fields = dict(row)
    for name in ("evidence_ids", "actions", "entities"):
        fields[name] = tuple(fields[name])
    return Event(**fields)


def _read_refusals(segment_id: str, stored: Sequence[dict]) -> tuple[Refusal, ...]:
    return tuple(Refusal(segment_id, **item) for item in stored)


def _read_observation(row) -> Observation:
    return Observation(
        id=row["id"],
        event_id=row["event_id"],
        claim=_read_claim(row),
        source=row["source"],
    )


class PostgresStore:
    """Persistent bank-isolated memory using PostgreSQL and pgvector."""

    def __init__(self, dsn: str):
        self._dsn = dsn
        self._snapshot_connection = None

    @contextmanager
    def _connect(self):
        if self._snapshot_connection is not None:
            yield self._snapshot_connection
        else:
            with psycopg.connect(self._dsn, row_factory=dict_row) as connection:
                yield connection

    def initialize(self) -> None:
        schema = files("duetmem.store").joinpath("schema.sql").read_text(encoding="utf-8")
        with self._connect() as connection:
            connection.execute("SELECT pg_advisory_xact_lock(hashtextextended('duetmem:init', 0))")
            connection.execute(schema, prepare=False)

    @contextmanager
    def read_snapshot(self) -> Iterator["PostgresStore"]:
        """Read facts, policies and their evidence at the same database snapshot."""
        if self._snapshot_connection is not None:
            yield self
            return
        with self._connect() as connection:
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            reader = PostgresStore(self._dsn)
            reader._snapshot_connection = connection
            yield reader

    def retain(
        self,
        bank_id: str,
        evidence: Sequence[Evidence],
        facts: Sequence[FactWrite],
        policies: Sequence[Policy],
        embeddings: Mapping[str, Sequence[float]],
        events: Sequence[Event] = (),
        event_embeddings: Mapping[str, Sequence[float]] | None = None,
    ) -> None:
        vectors = event_embeddings or {}
        with self._write_transaction(bank_id, evidence, embeddings) as connection:
            self._validate_references(connection, bank_id, (*facts, *events), policies)
            for event in events:
                self._write_event(connection, bank_id, event, vectors.get(event.id))
            for fact in facts:
                self._write_fact(connection, bank_id, fact)
                self._revisit(connection, bank_id, fact.key, fact.valid_from)
            for policy in policies:
                self._write_policy(connection, bank_id, policy)

    def absorb(
        self,
        bank_id: str,
        segment_id: str,
        number: int,
        evidence: Sequence[Evidence],
        embeddings: Mapping[str, Sequence[float]],
        extraction: Extraction,
        event_embeddings: Mapping[str, Sequence[float]],
        minimum_support: int,
    ) -> tuple[list[UpdateDecision], tuple[Refusal, ...]] | None:
        """Store what pass number over a conversation segment adds, exactly once.

        Returns the update decisions and the records that were refused, or
        None when that pass is already stored. A refused record leaves no
        partial write and does not block the rest of the segment. The refused
        records are kept with the segment until a later pass replaces them.
        """
        require_text(segment_id, "segment_id")
        decisions, refused = [], list(extraction.refused)

        def attempt(record_id: str, write) -> None:
            try:
                with connection.transaction():
                    write()
            except ValueError as problem:
                kind, record = extraction.reported[record_id]
                refused.append(Refusal(segment_id, kind, record, str(problem)))

        with self._write_transaction(bank_id, evidence, embeddings) as connection:
            marked = connection.execute(
                """
                INSERT INTO duetmem_segments AS stored (bank_id, id, passes) VALUES (%s, %s, %s)
                ON CONFLICT (bank_id, id) DO UPDATE SET passes = EXCLUDED.passes
                WHERE stored.passes = EXCLUDED.passes - 1
                RETURNING id
                """,
                (bank_id, segment_id, number),
            ).fetchone()
            if marked is None:
                return None
            for event in extraction.events:
                def write_event(event=event):
                    self._validate_references(connection, bank_id, (event,), ())
                    self._write_event(connection, bank_id, event, event_embeddings.get(event.id))
                attempt(event.id, write_event)
            for event_id, sources in extraction.retold.items():
                attempt(
                    event_id,
                    lambda event_id=event_id, sources=sources: self._cite_event(
                        connection, bank_id, event_id, sources
                    ),
                )
            for observation in extraction.observations:
                attempt(
                    observation.id,
                    lambda observation=observation: decisions.append(
                        self._observe(connection, bank_id, observation, minimum_support)
                    ),
                )
            for policy in extraction.policies:
                def write_policy(policy=policy):
                    self._validate_references(connection, bank_id, (), (policy,))
                    self._write_policy(connection, bank_id, policy)
                attempt(policy.id, write_policy)
            for outcome in extraction.outcomes:
                attempt(
                    outcome.id,
                    lambda outcome=outcome: self._write_outcome(connection, bank_id, outcome),
                )
            kept = [
                {"kind": item.kind, "record": item.record, "reason": item.reason}
                for item in refused
            ]
            connection.execute(
                "UPDATE duetmem_segments SET refused = %s WHERE bank_id = %s AND id = %s",
                (Jsonb(kept), bank_id, segment_id),
            )
        return decisions, tuple(refused)

    def segment(self, bank_id: str, segment_id: str) -> tuple[int, tuple[Refusal, ...]] | None:
        """How many passes have read a segment and the records still refused."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT passes, refused FROM duetmem_segments WHERE bank_id = %s AND id = %s",
                (bank_id, segment_id),
            ).fetchone()
        return row and (row["passes"], _read_refusals(segment_id, row["refused"]))

    def refusals(self, bank_id: str) -> tuple[Refusal, ...]:
        """Every record in the bank that was refused and has not been corrected."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, refused FROM duetmem_segments
                WHERE bank_id = %s AND refused <> '[]' ORDER BY id
                """,
                (bank_id,),
            ).fetchall()
        return tuple(item for row in rows for item in _read_refusals(row["id"], row["refused"]))

    def segment_events(self, bank_id: str, segment_id: str) -> tuple[Event, ...]:
        """Events that earlier passes stored from a segment."""
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT {_EVENT_FIELDS} FROM duetmem_events
                WHERE bank_id = %s AND (starts_with(id, %s) OR starts_with(id, %s))
                ORDER BY id
                """,
                (bank_id, f"{segment_id}/", f"{segment_id}~"),
            ).fetchall()
        return tuple(map(_read_event, rows))

    def record_outcome(
        self,
        bank_id: str,
        outcome: Outcome,
        evidence: Sequence[Evidence],
        embeddings: Mapping[str, Sequence[float]],
    ) -> None:
        with self._write_transaction(bank_id, evidence, embeddings) as connection:
            self._write_outcome(connection, bank_id, outcome)

    @contextmanager
    def _write_transaction(
        self,
        bank_id: str,
        evidence: Sequence[Evidence],
        embeddings: Mapping[str, Sequence[float]],
    ):
        require_text(bank_id, "bank_id")
        if set(embeddings).difference(item.id for item in evidence):
            raise ValueError("An embedding must refer to evidence in the write batch")
        vectors = {item_id: _vector_literal(vector) for item_id, vector in embeddings.items()}
        with self._connect() as connection:
            # A bank-local lock keeps reference checks and appends consistent across writers.
            connection.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
            connection.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended('duetmem:bank:' || %s, 0))",
                (bank_id,),
            )
            for item in evidence:
                self._write_evidence(connection, bank_id, item, vectors.get(item.id))
            yield connection

    def observe(
        self,
        bank_id: str,
        observation: Observation,
        evidence: Sequence[Evidence],
        embeddings: Mapping[str, Sequence[float]],
        minimum_support: int,
    ) -> UpdateDecision:
        """Persist an observation and apply its decision in the same bank transaction."""
        with self._write_transaction(bank_id, evidence, embeddings) as connection:
            return self._observe(connection, bank_id, observation, minimum_support)

    def _observe(
        self, connection, bank_id: str, observation: Observation, minimum_support: int
    ) -> UpdateDecision:
        claim = observation.claim
        existing = connection.execute(
            f"""
            SELECT id, event_id, source, {_CLAIM_FIELDS},
                decision_status, support, decision_evidence_ids, decision_valid_from,
                decision_scope
            FROM duetmem_observations
            WHERE bank_id = %s AND id = %s
            """,
            (bank_id, observation.id),
        ).fetchone()
        if existing is not None:
            if _read_observation(existing) != observation:
                raise ValueError(f"Conflicting observation ID {observation.id!r}")
            scope = existing["decision_scope"]
            return UpdateDecision(
                status=existing["decision_status"],
                support=existing["support"],
                evidence_ids=tuple(existing["decision_evidence_ids"]),
                valid_from=existing["decision_valid_from"],
                scope=claim.scope if scope is None else scope,
            )

        roles = self._validate_references(connection, bank_id, (claim,), ())
        if observation.source == "explicit" and _FIRSTHAND_ROLES.isdisjoint(roles.values()):
            raise ValueError("Explicit observations require user, tool, or feedback evidence")
        decision = self._decide(connection, bank_id, observation, minimum_support)
        connection.execute(
            """
            INSERT INTO duetmem_observations (
                bank_id, id, event_id, source, subject, attribute, value, kind, scope,
                valid_from, evidence_ids, decision_status, support, decision_evidence_ids,
                decision_valid_from, decision_scope, minimum_support
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                bank_id, observation.id, observation.event_id, observation.source, claim.subject,
                claim.attribute, claim.value, claim.kind, Jsonb(claim.scope), claim.valid_from,
                list(claim.evidence_ids), decision.status, decision.support,
                list(decision.evidence_ids), decision.valid_from, Jsonb(decision.scope),
                minimum_support,
            ),
        )
        self._revisit(connection, bank_id, claim.key, claim.valid_from)
        return decision

    def _revisit(self, connection, bank_id: str, key: tuple[str, str, str], after: datetime) -> None:
        """Decide again the later observations that a late arrival can change.

        An observation that reinforced an earlier version or stayed pending
        depended on what preceded it. One that set its own version keeps it.
        """
        rows = connection.execute(
            f"""
            SELECT id, event_id, source, {_CLAIM_FIELDS}, minimum_support
            FROM duetmem_observations
            WHERE bank_id = %s AND subject = %s AND attribute = %s AND kind = %s
                AND valid_from > %s AND decision_status IN ('reinforced', 'pending')
            ORDER BY valid_from, event_id, id
            """,
            (bank_id, *key, after),
        ).fetchall()
        for row in rows:
            decision = self._decide(
                connection, bank_id, _read_observation(row), row["minimum_support"]
            )
            connection.execute(
                """
                UPDATE duetmem_observations
                SET decision_status = %s, support = %s, decision_evidence_ids = %s,
                    decision_valid_from = %s, decision_scope = %s
                WHERE bank_id = %s AND id = %s
                """,
                (
                    decision.status, decision.support, list(decision.evidence_ids),
                    decision.valid_from, Jsonb(decision.scope), bank_id, row["id"],
                ),
            )

    def _decide(
        self, connection, bank_id: str, observation: Observation, minimum_support: int
    ) -> UpdateDecision:
        """Judge an observation against what held at its time and apply the result."""
        claim = observation.claim
        key = (bank_id, claim.subject, claim.attribute, claim.kind)
        # Every scope this observation can touch lies within the claimed one.
        rows = connection.execute(
            f"""
            SELECT DISTINCT ON (scope) {_CLAIM_FIELDS}
            FROM duetmem_facts
            WHERE bank_id = %s AND subject = %s AND attribute = %s
                AND kind = %s AND scope <@ %s AND valid_from <= %s
            ORDER BY scope, valid_from DESC
            """,
            (*key, Jsonb(claim.scope), claim.valid_from),
        ).fetchall()
        current = {_scope_key(row["scope"]): _read_claim(row) for row in rows}

        targets = [claim.scope]
        candidates = ()
        if observation.source == "inferred":
            rows = connection.execute(
                f"""
                SELECT id, event_id, source, {_CLAIM_FIELDS}
                FROM duetmem_observations
                WHERE bank_id = %s AND subject = %s AND attribute = %s
                    AND kind = %s AND source = 'inferred' AND valid_from <= %s
                """,
                (*key, claim.valid_from),
            ).fetchall()
            candidates = tuple(sorted(
                (*map(_read_observation, rows), observation),
                key=lambda item: (item.claim.valid_from, item.event_id, item.id),
            ))
            targets = target_scopes(observation, candidates)
            # Broader knowledge that already holds this value is reinforced.
            targets += [
                fact.scope for fact in current.values()
                if fact.value == claim.value and fact.scope not in targets
            ]

        decisions = [
            decide_update(
                replace(observation, claim=replace(claim, scope=scope)),
                current.get(_scope_key(scope)), candidates, minimum_support,
            )
            for scope in targets
        ]
        for decision in decisions:
            if decision.valid_from is not None:
                fact = replace(
                    claim, scope=decision.scope, valid_from=decision.valid_from,
                    evidence_ids=decision.evidence_ids,
                )
                self._write_fact(connection, bank_id, fact)
        return next((item for item in decisions if item.status != "pending"), decisions[0])

    @staticmethod
    def _write_evidence(connection, bank_id: str, item: Evidence, vector: str | None) -> None:
        row = connection.execute(
            """
            INSERT INTO duetmem_evidence AS stored
                (bank_id, id, session_id, turn_id, role, text, recorded_at, occurred_at, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
            ON CONFLICT (bank_id, id) DO UPDATE
                SET embedding = COALESCE(stored.embedding, EXCLUDED.embedding)
            WHERE stored.session_id = EXCLUDED.session_id
                AND stored.turn_id = EXCLUDED.turn_id
                AND stored.role = EXCLUDED.role
                AND stored.text = EXCLUDED.text
                AND stored.recorded_at = EXCLUDED.recorded_at
                AND stored.occurred_at IS NOT DISTINCT FROM EXCLUDED.occurred_at
                AND (stored.embedding IS NULL OR EXCLUDED.embedding IS NULL
                    OR stored.embedding = EXCLUDED.embedding)
            RETURNING id
            """,
            (
                bank_id, item.id, item.session_id, item.turn_id, item.role, item.text,
                item.recorded_at, item.occurred_at, vector,
            ),
        ).fetchone()
        if row is None:
            raise ValueError(f"Conflicting evidence ID {item.id!r}")

    @staticmethod
    def _validate_references(
        connection, bank_id: str, records: Sequence[FactWrite | Event], policies: Sequence[Policy]
    ) -> dict[str, str]:
        references = {item_id for item in (*records, *policies) for item_id in item.evidence_ids}
        validations = {policy.validated_by for policy in policies if policy.validated_by is not None}
        references |= validations
        if not references:
            return {}
        rows = connection.execute(
            "SELECT id, role FROM duetmem_evidence WHERE bank_id = %s AND id = ANY(%s::text[])",
            (bank_id, sorted(references)),
        ).fetchall()
        roles = {row["id"]: row["role"] for row in rows}
        missing = references.difference(roles)
        if missing:
            raise ValueError(f"Unknown evidence in this bank: {', '.join(sorted(missing))}")
        if any(roles[item_id] != "feedback" for item_id in validations):
            raise ValueError("Policy validation must refer to feedback evidence")
        return roles

    @staticmethod
    def _write_fact(connection, bank_id: str, fact: FactWrite) -> None:
        row = connection.execute(
            f"""
            INSERT INTO duetmem_facts AS stored
                (bank_id, subject, attribute, value, kind, scope, valid_from, evidence_ids)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (bank_id, subject, attribute, kind, scope, valid_from) DO UPDATE
                SET evidence_ids = {_merged_sources("EXCLUDED.evidence_ids")}
            WHERE stored.value = EXCLUDED.value
            RETURNING valid_from
            """,
            (
                bank_id, fact.subject, fact.attribute, fact.value, fact.kind, Jsonb(fact.scope),
                fact.valid_from, list(dict.fromkeys(fact.evidence_ids)),
            ),
        ).fetchone()
        if row is None:
            raise ValueError(f"Conflicting values for {fact.subject}.{fact.attribute} at {fact.valid_from}")

    @staticmethod
    def _write_event(connection, bank_id: str, event: Event, embedding) -> None:
        row = connection.execute(
            f"""
            INSERT INTO duetmem_events AS stored (
                bank_id, id, kind, subject, summary, outcome, actions, context, entities,
                occurred_at, recorded_at, evidence_ids, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
            ON CONFLICT (bank_id, id) DO UPDATE
                SET evidence_ids = {_merged_sources("EXCLUDED.evidence_ids")},
                    embedding = COALESCE(stored.embedding, EXCLUDED.embedding)
            WHERE stored.kind = EXCLUDED.kind
                AND stored.subject = EXCLUDED.subject
                AND stored.summary = EXCLUDED.summary
                AND stored.outcome IS NOT DISTINCT FROM EXCLUDED.outcome
                AND stored.actions = EXCLUDED.actions
                AND stored.context = EXCLUDED.context
                AND stored.entities = EXCLUDED.entities
                AND stored.occurred_at IS NOT DISTINCT FROM EXCLUDED.occurred_at
                AND stored.recorded_at = EXCLUDED.recorded_at
            RETURNING id
            """,
            (
                bank_id, event.id, event.kind, event.subject, event.summary, event.outcome,
                list(event.actions), Jsonb(event.context), list(event.entities),
                event.occurred_at, event.recorded_at, list(event.evidence_ids),
                _vector_literal(embedding),
            ),
        ).fetchone()
        if row is None:
            raise ValueError(f"Conflicting event ID {event.id!r}")

    def _cite_event(self, connection, bank_id: str, event_id: str, sources: Sequence[str]) -> None:
        """Attach a retelling to the experience it describes."""
        row = connection.execute(
            f"""
            UPDATE duetmem_events AS stored
            SET evidence_ids = {_merged_sources("%s::text[]")}
            WHERE bank_id = %s AND id = %s
            RETURNING id
            """,
            (list(sources), bank_id, event_id),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown event in this bank: {event_id}")
        missing = set(sources).difference(
            item.id for item in self._evidence(connection, bank_id, sources)
        )
        if missing:
            raise ValueError(f"Unknown evidence in this bank: {', '.join(sorted(missing))}")

    def _write_policy(self, connection, bank_id: str, policy: Policy) -> None:
        requirement = Jsonb(asdict(policy.requires_fact)) if policy.requires_fact is not None else None
        row = connection.execute(
            """
            INSERT INTO duetmem_policies AS stored (
                bank_id, id, goal, steps, evidence_ids, conditions, effects, requires_fact,
                validated_by, kind, recovery, supersedes
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (bank_id, id) DO UPDATE
                SET validated_by = COALESCE(stored.validated_by, EXCLUDED.validated_by)
            WHERE stored.goal = EXCLUDED.goal
                AND stored.steps = EXCLUDED.steps
                AND stored.evidence_ids @> EXCLUDED.evidence_ids
                AND EXCLUDED.evidence_ids @> stored.evidence_ids
                AND stored.conditions = EXCLUDED.conditions
                AND stored.effects = EXCLUDED.effects
                AND stored.requires_fact IS NOT DISTINCT FROM EXCLUDED.requires_fact
                AND stored.kind = EXCLUDED.kind
                AND stored.recovery = EXCLUDED.recovery
                AND stored.supersedes IS NOT DISTINCT FROM EXCLUDED.supersedes
                AND (stored.validated_by IS NULL OR EXCLUDED.validated_by IS NULL
                    OR stored.validated_by = EXCLUDED.validated_by)
            RETURNING id
            """,
            (
                bank_id, policy.id, policy.goal, list(policy.steps),
                list(dict.fromkeys(policy.evidence_ids)), Jsonb(policy.conditions),
                Jsonb(policy.effects), requirement, policy.validated_by, policy.kind,
                list(policy.recovery), policy.supersedes,
            ),
        ).fetchone()
        if row is None:
            raise ValueError(f"Conflicting policy ID {policy.id!r}")
        if policy.validated_by is not None:
            # The validating feedback is the policy's first successful use.
            first_use = Outcome(f"{policy.id}:{policy.validated_by}", policy.id, True, policy.validated_by)
            self._write_outcome(connection, bank_id, first_use)

    @staticmethod
    def _write_outcome(connection, bank_id: str, outcome: Outcome) -> None:
        known = connection.execute(
            """
            SELECT
                (SELECT role FROM duetmem_evidence WHERE bank_id = %s AND id = %s) AS role,
                EXISTS (SELECT FROM duetmem_policies WHERE bank_id = %s AND id = %s) AS policy
            """,
            (bank_id, outcome.evidence_id, bank_id, outcome.policy_id),
        ).fetchone()
        if not known["policy"]:
            raise ValueError(f"Unknown policy in this bank: {outcome.policy_id}")
        if known["role"] is None:
            raise ValueError(f"Unknown evidence in this bank: {outcome.evidence_id}")
        if known["role"] not in _FIRSTHAND_ROLES:
            raise ValueError("An outcome must refer to user, tool, or feedback evidence")
        row = connection.execute(
            """
            INSERT INTO duetmem_outcomes AS stored
                (bank_id, id, policy_id, success, evidence_id, context, environment)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (bank_id, id) DO UPDATE SET success = stored.success
            WHERE stored.policy_id = EXCLUDED.policy_id
                AND stored.success = EXCLUDED.success
                AND stored.evidence_id = EXCLUDED.evidence_id
                AND stored.context = EXCLUDED.context
                AND stored.environment = EXCLUDED.environment
            RETURNING id
            """,
            (
                bank_id, outcome.id, outcome.policy_id, outcome.success, outcome.evidence_id,
                Jsonb(outcome.context), Jsonb(outcome.environment),
            ),
        ).fetchone()
        if row is None:
            raise ValueError(f"Conflicting outcome ID {outcome.id!r}")

    def fact_versions(
        self, bank_id: str, as_of: datetime | None = None
    ) -> tuple[FactVersion, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                WITH versions AS (
                    SELECT subject, attribute, value, kind, scope, valid_from, evidence_ids,
                        lead(valid_from) OVER (
                            PARTITION BY subject, attribute, kind, scope ORDER BY valid_from
                        ) AS valid_to
                    FROM duetmem_facts
                    WHERE bank_id = %s
                )
                SELECT * FROM versions
                WHERE %s::timestamptz IS NULL
                    OR (valid_from <= %s AND (valid_to IS NULL OR %s < valid_to))
                ORDER BY subject, attribute, kind, scope, valid_from
                """,
                (bank_id, as_of, as_of, as_of),
            ).fetchall()
        return tuple(FactVersion(**{**row, "evidence_ids": tuple(row["evidence_ids"])}) for row in rows)

    def observations(self, bank_id: str) -> tuple[Observation, ...]:
        """Read accepted input observations, including claims that stayed pending."""
        require_text(bank_id, "bank_id")
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT id, event_id, source, {_CLAIM_FIELDS}
                FROM duetmem_observations WHERE bank_id = %s
                ORDER BY valid_from, event_id, id
                """,
                (bank_id,),
            ).fetchall()
        return tuple(_read_observation(row) for row in rows)

    def pending_claims(self, bank_id: str) -> tuple[FactWrite, ...]:
        """Inferred values still waiting for independent support.

        A value that current knowledge already holds for the same or a broader
        scope is no longer a hypothesis.
        """
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT DISTINCT ON (subject, attribute, kind, scope, value) {_CLAIM_FIELDS}
                FROM duetmem_observations AS pending
                WHERE bank_id = %s AND source = 'inferred' AND decision_status = 'pending'
                    AND NOT EXISTS (
                        SELECT FROM duetmem_facts AS fact
                        WHERE fact.bank_id = pending.bank_id AND fact.subject = pending.subject
                            AND fact.attribute = pending.attribute AND fact.kind = pending.kind
                            AND fact.scope <@ pending.scope AND fact.value = pending.value
                            AND NOT EXISTS (
                                SELECT FROM duetmem_facts AS newer
                                WHERE newer.bank_id = fact.bank_id AND newer.subject = fact.subject
                                    AND newer.attribute = fact.attribute AND newer.kind = fact.kind
                                    AND newer.scope = fact.scope AND newer.valid_from > fact.valid_from
                            )
                    )
                ORDER BY subject, attribute, kind, scope, value, valid_from DESC
                """,
                (bank_id,),
            ).fetchall()
        return tuple(map(_read_claim, rows))

    def policies(self, bank_id: str, goal: str | None = None) -> tuple[Policy, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT {_POLICY_FIELDS}
                FROM duetmem_policies
                WHERE bank_id = %s AND (%s::text IS NULL OR goal = %s)
                ORDER BY id
                """,
                (bank_id, goal, goal),
            ).fetchall()
        result = []
        for row in rows:
            if row["requires_fact"] is not None:
                row["requires_fact"] = FactRequirement(**row["requires_fact"])
            for name in ("steps", "evidence_ids", "recovery"):
                row[name] = tuple(row[name])
            result.append(Policy(**row))
        return tuple(result)

    def outcomes(
        self, bank_id: str, policy_ids: Sequence[str], as_of: datetime | None = None
    ) -> dict[str, list[Outcome]]:
        """Uses of each policy known by as_of, oldest first."""
        history: dict[str, list[Outcome]] = {}
        if not policy_ids:
            return history
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT used.id, policy_id, success, evidence_id, context, environment
                FROM duetmem_outcomes AS used
                JOIN duetmem_evidence AS source
                    ON source.bank_id = used.bank_id AND source.id = used.evidence_id
                WHERE used.bank_id = %s AND policy_id = ANY(%s::text[])
                    AND (%s::timestamptz IS NULL OR source.recorded_at <= %s)
                ORDER BY source.recorded_at, used.id
                """,
                (bank_id, list(policy_ids), as_of, as_of),
            ).fetchall()
        for row in rows:
            history.setdefault(row["policy_id"], []).append(Outcome(**row))
        return history

    def search_events(
        self,
        bank_id: str,
        query: str,
        embedding: Sequence[float] | None,
        limit: int,
        *,
        as_of: datetime | None = None,
        time_range: tuple[datetime, datetime] | None = None,
        routes: frozenset[str] = ROUTES,
    ) -> tuple[Event, ...]:
        """Fuse keyword, vector, entity and time recall over remembered events.

        The entity route follows names the query mentions and names shared
        with the best direct matches. The time route applies when the query
        asks about a period. as_of is the time by which an event was known.
        """
        if type(limit) is not int or limit < 0:
            raise ValueError("Event search limit must be a nonnegative integer")
        if not routes <= ROUTES:
            raise ValueError(f"Unknown retrieval routes: {', '.join(sorted(routes - ROUTES))}")
        if limit == 0:
            return ()
        start, end = time_range or (None, None)
        text = query.lower()
        with self._connect() as connection:
            names = connection.execute(
                """
                SELECT DISTINCT lower(name) AS name
                FROM duetmem_events, unnest(entities) AS name WHERE bank_id = %s
                    AND (%s::timestamptz IS NULL OR recorded_at <= %s)
                """,
                (bank_id, as_of, as_of),
            ).fetchall() if "entity" in routes else ()
            # A Latin name must stand as a whole word. Chinese has no word breaks.
            mentioned = [
                row["name"] for row in names
                if re.search(rf"(?<![a-z0-9]){re.escape(row['name'])}(?![a-z0-9])", text)
            ]
            rows = connection.execute(
                f"""
                WITH params AS (
                    SELECT %s::timestamptz AS as_of,
                        websearch_to_tsquery('simple'::regconfig, %s) AS terms,
                        %s::vector(384) AS query_vector,
                        %s::timestamptz AS range_start, %s::timestamptz AS range_end
                ), known AS (
                    SELECT id, entities, keywords, embedding,
                        COALESCE(occurred_at, recorded_at) AS happened
                    FROM duetmem_events, params
                    WHERE bank_id = %s
                        AND (as_of IS NULL OR recorded_at <= as_of)
                ), by_keyword AS (
                    SELECT id, row_number() OVER (
                        ORDER BY ts_rank_cd(keywords, terms) DESC, id
                    ) AS position
                    FROM known, params
                    WHERE %s AND keywords @@ terms
                    ORDER BY position LIMIT %s
                ), by_vector AS (
                    SELECT id, row_number() OVER (
                        ORDER BY embedding <=> query_vector, id
                    ) AS position
                    FROM known, params
                    WHERE %s AND embedding IS NOT NULL AND query_vector IS NOT NULL
                    ORDER BY position LIMIT %s
                ), named AS (
                    SELECT unnest(%s::text[]) AS name
                    UNION
                    SELECT lower(name) FROM known, unnest(entities) AS name
                    WHERE id IN (
                        SELECT id FROM by_keyword WHERE position <= 3
                        UNION ALL SELECT id FROM by_vector WHERE position <= 3
                    )
                ), by_entity AS (
                    SELECT id, row_number() OVER (
                        ORDER BY shared DESC, happened DESC, id
                    ) AS position
                    FROM (
                        SELECT id, happened, (
                            SELECT count(*) FROM unnest(entities) AS name
                            WHERE lower(name) IN (SELECT name FROM named)
                        ) AS shared
                        FROM known
                    ) AS linked
                    WHERE %s AND shared > 0
                    ORDER BY position LIMIT %s
                ), by_time AS (
                    SELECT id, row_number() OVER (
                        ORDER BY abs(extract(epoch FROM
                            happened - (range_start + (range_end - range_start) / 2))), id
                    ) AS position
                    FROM known, params
                    WHERE %s AND happened BETWEEN range_start AND range_end
                    ORDER BY position LIMIT %s
                ), scores AS (
                    SELECT id AS event_id, sum(1.0 / (60 + position)) AS score
                    FROM (
                        SELECT * FROM by_keyword UNION ALL SELECT * FROM by_vector
                        UNION ALL SELECT * FROM by_entity UNION ALL SELECT * FROM by_time
                    ) AS ranks GROUP BY id
                )
                SELECT {_EVENT_FIELDS}
                FROM duetmem_events, scores, params
                WHERE id = event_id AND bank_id = %s
                ORDER BY score DESC,
                    abs(extract(epoch FROM COALESCE(occurred_at, recorded_at)
                        - COALESCE(as_of, now()))),
                    id
                LIMIT %s
                """,
                (
                    as_of, _any_word(query), _vector_literal(embedding), start, end, bank_id,
                    "keyword" in routes, limit, "vector" in routes, limit,
                    mentioned, "entity" in routes, limit, "time" in routes, limit,
                    bank_id, limit,
                ),
            ).fetchall()
        return tuple(map(_read_event, rows))

    def get_evidence(self, bank_id: str, ids: Sequence[str]) -> tuple[Evidence, ...]:
        if not ids:
            return ()
        with self._connect() as connection:
            return self._evidence(connection, bank_id, ids)

    def nearby_user_evidence(
        self, bank_id: str, seed_ids: Sequence[str], *, as_of: datetime,
    ) -> tuple[Evidence, ...]:
        """Read nearby original user turns in the same visible numbered session."""
        if not seed_ids:
            return ()
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT {", ".join(f"nearby.{name}" for name in _EVIDENCE_FIELDS.split(", "))}
                FROM unnest(%s::text[]) WITH ORDINALITY AS seeds(id, position)
                JOIN duetmem_evidence AS seed ON seed.id = seeds.id AND seed.bank_id = %s
                CROSS JOIN LATERAL (
                    SELECT * FROM (
                        SELECT {_EVIDENCE_FIELDS}, CASE
                            WHEN turn_id ~ '^[0-9]{{1,12}}$' AND seed.turn_id ~ '^[0-9]{{1,12}}$'
                                THEN abs(turn_id::bigint - seed.turn_id::bigint)
                            END AS distance
                        FROM duetmem_evidence
                        WHERE bank_id = seed.bank_id AND session_id = seed.session_id
                            AND role = 'user' AND recorded_at <= %s
                    ) AS adjacent
                    WHERE distance BETWEEN 1 AND 2
                    ORDER BY distance, id LIMIT 4
                ) AS nearby
                WHERE seed.recorded_at <= %s
                ORDER BY seeds.position, nearby.distance, nearby.id
                """,
                (list(seed_ids), bank_id, as_of, as_of),
            ).fetchall()
        unique = {row["id"]: Evidence(**row) for row in rows}
        return tuple(unique.values())

    @staticmethod
    def _evidence(connection, bank_id: str, ids: Sequence[str]) -> tuple[Evidence, ...]:
        item_ids = list(ids)
        rows = connection.execute(
            f"""
            SELECT {_EVIDENCE_FIELDS}
            FROM duetmem_evidence WHERE bank_id = %s AND id = ANY(%s::text[])
            ORDER BY array_position(%s::text[], id)
            """,
            (bank_id, item_ids, item_ids),
        ).fetchall()
        return tuple(Evidence(**row) for row in rows)

    def search_evidence(
        self,
        bank_id: str,
        query: str,
        embedding: Sequence[float] | None,
        limit: int,
        *,
        as_of: datetime | None = None,
        time_range: tuple[datetime, datetime] | None = None,
        roles: Sequence[str] | None = None,
    ) -> tuple[Evidence, ...]:
        if type(limit) is not int or limit < 0:
            raise ValueError("Evidence search limit must be a nonnegative integer")
        if limit == 0:
            return ()
        vector = _vector_literal(embedding)
        terms = _any_word(query)
        start, end = time_range or (None, None)
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                WITH params AS (
                    SELECT %s::text AS bank, %s::timestamptz AS as_of,
                        websearch_to_tsquery('simple'::regconfig, %s) AS terms,
                        %s::vector(384) AS query_vector,
                        %s::timestamptz AS range_start, %s::timestamptz AS range_end,
                        %s::text[] AS search_roles
                ), by_keyword AS (
                    SELECT id, row_number() OVER (
                        ORDER BY ts_rank_cd(keywords, terms) DESC, id
                    ) AS position
                    FROM duetmem_evidence, params
                    WHERE bank_id = bank AND keywords @@ terms
                        AND (search_roles IS NULL OR role = ANY(search_roles))
                        AND (as_of IS NULL OR recorded_at <= as_of)
                        AND (range_start IS NULL OR COALESCE(occurred_at, recorded_at)
                            BETWEEN range_start AND range_end)
                    ORDER BY position LIMIT %s
                ), by_vector AS (
                    SELECT id, row_number() OVER (
                        ORDER BY embedding <=> query_vector, id
                    ) AS position
                    FROM duetmem_evidence, params
                    WHERE bank_id = bank AND embedding IS NOT NULL AND query_vector IS NOT NULL
                        AND (search_roles IS NULL OR role = ANY(search_roles))
                        AND (as_of IS NULL OR recorded_at <= as_of)
                        AND (range_start IS NULL OR COALESCE(occurred_at, recorded_at)
                            BETWEEN range_start AND range_end)
                    ORDER BY position LIMIT %s
                ), scores AS (
                    SELECT id AS evidence_id, sum(1.0 / (60 + position)) AS score
                    FROM (
                        SELECT * FROM by_keyword UNION ALL SELECT * FROM by_vector
                    ) AS ranks GROUP BY id
                )
                SELECT {_EVIDENCE_FIELDS}
                FROM duetmem_evidence, scores, params
                WHERE id = evidence_id AND bank_id = bank
                ORDER BY score DESC, id LIMIT %s
                """,
                (bank_id, as_of, terms, vector, start, end,
                 None if roles is None else list(roles), limit, limit, limit),
            ).fetchall()
        return tuple(Evidence(**row) for row in rows)
