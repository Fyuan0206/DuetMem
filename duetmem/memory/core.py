from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, replace
from datetime import datetime

from .assemble import assemble
from .extract import extraction_prompt, parse_extraction, segment_id, segments
from .models import (
    Event,
    Evidence,
    FactBundle,
    FactVersion,
    FactWrite,
    Ingested,
    Observation,
    Outcome,
    Policy,
    Recall,
    UpdateDecision,
    context_values,
    require_text,
    require_timestamp,
)
from .procedure import assess
from .select import Selection, rank_facts, select_applicable, select_knowledge, select_latest
from ..store import ROUTES, PostgresStore


def _estimate_tokens(text: str) -> int:
    return -(-len(text.encode("utf-8")) // 4)


def _event_text(event: Event) -> str:
    return f"{event.summary} {event.outcome or ''}".strip()


def _versions(facts: Sequence[FactWrite]) -> tuple[FactVersion, ...]:
    """Give offline claims effective intervals without overwriting explicit ends."""
    timelines = defaultdict(list)
    for fact in facts:
        version = fact if isinstance(fact, FactVersion) else FactVersion(**asdict(fact))
        timelines[(fact.key, tuple(sorted(fact.scope.items())))].append(version)
    result = []
    for timeline in timelines.values():
        starts = sorted({fact.valid_from for fact in timeline})
        next_start = dict(zip(starts, starts[1:]))
        for fact in timeline:
            end = next_start.get(fact.valid_from)
            if end is not None and (fact.valid_to is None or end < fact.valid_to):
                fact = replace(fact, valid_to=end)
            result.append(fact)
    return tuple(result)


def _bundles(selection: Selection, sources: Mapping[str, Evidence]) -> tuple[FactBundle, ...]:
    def cited(fact: FactVersion | None) -> tuple[Evidence, ...]:
        if fact is None:
            return ()
        return tuple(sources[source] for source in fact.evidence_ids if source in sources)

    return tuple(FactBundle(current, cited(current), prior, cited(prior))
                 for current, prior in selection.pairs)


def _validate_recall(query: str, as_of: datetime, token_budget: int | None) -> None:
    if not isinstance(query, str) or "\0" in query:
        raise ValueError("query must be text without null bytes")
    require_timestamp(as_of, "as_of")
    if token_budget is not None and (type(token_budget) is not int or token_budget < 0):
        raise ValueError("token_budget must be a non-negative integer")


class DuetMem:
    """Retain evidence and assemble factual and procedural memory for a request.

    embed maps text to a 384-dimensional vector. complete answers a prompt and
    is needed only by ingest. rerank scores passages against a query.
    count_tokens measures text for the token budget.
    """

    def __init__(
        self,
        store: PostgresStore,
        embed: Callable[[str], Sequence[float]] | None = None,
        complete: Callable[[str], str] | None = None,
        rerank: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
        count_tokens: Callable[[str], int] = _estimate_tokens,
    ) -> None:
        self.store = store
        self.embed = embed
        self.complete = complete
        self.rerank = rerank
        self.count_tokens = count_tokens

    def _embeddings(self, evidence: Sequence[Evidence]) -> dict[str, Sequence[float]]:
        if self.embed is None:
            return {}
        return {item.id: self.embed(item.text) for item in evidence}

    def _event_embeddings(self, events: Sequence[Event]) -> dict[str, Sequence[float]]:
        if self.embed is None:
            return {}
        return {event.id: self.embed(_event_text(event)) for event in events}

    def retain(
        self,
        bank_id: str,
        *,
        evidence: Sequence[Evidence] = (),
        events: Sequence[Event] = (),
        facts: Sequence[FactWrite] = (),
        policies: Sequence[Policy] = (),
    ) -> None:
        """Write one batch. Records may cite existing or incoming evidence."""
        require_text(bank_id, "bank_id")
        records, experiences = tuple(evidence), tuple(events)
        self.store.retain(
            bank_id, records, tuple(facts), tuple(policies), self._embeddings(records),
            experiences, self._event_embeddings(experiences),
        )

    def observe(
        self,
        bank_id: str,
        observation: Observation,
        *,
        evidence: Sequence[Evidence] = (),
        minimum_support: int = 2,
    ) -> UpdateDecision:
        """Record an observation and promote it if its evidence warrants an update."""
        require_text(bank_id, "bank_id")
        if not isinstance(observation, Observation):
            raise ValueError("observation must be an Observation")
        if type(minimum_support) is not int or minimum_support < 2:
            raise ValueError("minimum_support must be an integer of at least two")
        records = tuple(evidence)
        return self.store.observe(bank_id, observation, records, self._embeddings(records), minimum_support)

    def record_outcome(
        self, bank_id: str, outcome: Outcome, *, evidence: Sequence[Evidence] = ()
    ) -> None:
        """Record whether one use of a policy worked. Recall reads its standing from these."""
        require_text(bank_id, "bank_id")
        if not isinstance(outcome, Outcome):
            raise ValueError("outcome must be an Outcome")
        records = tuple(evidence)
        self.store.record_outcome(bank_id, outcome, records, self._embeddings(records))

    def ingest(
        self,
        bank_id: str,
        evidence: Sequence[Evidence],
        *,
        minimum_support: int = 2,
        max_chars: int = 3000,
        attempts: int = 2,
        retry_refused: bool = False,
    ) -> Ingested:
        """Read conversation turns into events, knowledge and procedures.

        The language model extracts each segment against related memory, and
        the segment is stored in one transaction. A rerun skips stored
        segments. A segment whose reply cannot be read raises, so that no
        turn is silently left out. Records refused from a stored segment stay
        on file with it, and retry_refused reads such segments again for
        corrections of those records only.
        """
        require_text(bank_id, "bank_id")
        if self.complete is None:
            raise ValueError("ingest needs a language model")
        if type(minimum_support) is not int or minimum_support < 2:
            raise ValueError("minimum_support must be an integer of at least two")
        if type(attempts) is not int or attempts < 1:
            raise ValueError("attempts must be a positive integer")
        stored, decisions, refused = 0, [], []
        for segment in segments(tuple(evidence), max_chars):
            name = segment_id(segment)
            state = self.store.segment(bank_id, name)
            if state is None:
                number, outstanding = 1, ()
            elif retry_refused and state[1]:
                number, outstanding = state[0] + 1, state[1]
            else:
                continue
            text = " ".join(item.text for item in segment)
            embedding = self.embed(text) if self.embed else None
            related = self.store.search_events(
                bank_id, text, embedding, 8, routes=frozenset({"keyword", "vector"})
            )
            procedures = self.store.policies(bank_id)
            if outstanding:
                # Corrections refer to what earlier passes stored from this segment.
                own = self.store.segment_events(bank_id, name)
                related = (*own, *(event for event in related if event not in own))
                procedures = sorted(
                    procedures, key=lambda policy: not policy.id.startswith((f"{name}/", f"{name}~"))
                )
            procedures = procedures[:20]
            current = self.store.fact_versions(bank_id, segment[-1].recorded_at)
            request = extraction_prompt(
                segment,
                related,
                rank_facts(current, text, None, None, {})[:20],
                rank_facts(self.store.pending_claims(bank_id), text, None, None, {})[:10],
                procedures,
                outstanding,
            )
            for _ in range(attempts):
                try:
                    extraction = parse_extraction(
                        self.complete(request), segment, related, procedures, number, outstanding
                    )
                    break
                except ValueError as problem:
                    failure = problem
            else:
                raise ValueError(f"Segment {name} could not be extracted: {failure}")
            turns = segment if number == 1 else ()
            result = self.store.absorb(
                bank_id, name, number, turns, self._embeddings(turns), extraction,
                self._event_embeddings(extraction.events), minimum_support,
            )
            if result is None:
                continue
            stored += 1
            decisions.extend(result[0])
            refused.extend(result[1])
        return Ingested(stored, tuple(decisions), tuple(refused))

    def _best(self, query: str, items: Sequence, text: Callable, limit: int) -> tuple:
        if self.rerank is None or len(items) < 2 or not query.strip():
            return tuple(items[:limit])
        scores = self.rerank(query, [text(item) for item in items])
        order = sorted(range(len(items)), key=scores.__getitem__, reverse=True)
        return tuple(items[position] for position in order[:limit])

    def recall_from_candidates(
        self,
        bank_id: str,
        query: str,
        candidates: Sequence[Evidence],
        facts: Sequence[FactWrite] = (),
        *,
        as_of: datetime,
        context: Mapping[str, str] | None = None,
        subject: str | None = None,
        attribute: str | None = None,
        kind: str | None = None,
        query_object: str | None = None,
        knowledge_cutoff: datetime | None = None,
        token_budget: int | None = None,
        arm: str = "duetmem",
        fact_limit: int = 8,
    ) -> Recall:
        """Replay a caller-supplied, ranked snapshot without searching or using a model.

        Supply extracted claims to latest and versions from the same observations
        to duetmem. FactWrite inputs to duetmem are also accepted for controlled
        fixtures and are interpreted as accepted facts. The caller constructs
        the snapshot from a single bank and the visible history before writing.
        """
        require_text(bank_id, "bank_id")
        _validate_recall(query, as_of, token_budget)
        if type(fact_limit) is not int or fact_limit < 0:
            raise ValueError("fact_limit must be a non-negative integer")
        if arm not in ("raw", "latest", "duetmem"):
            raise ValueError("arm must be raw, latest, or duetmem")
        if knowledge_cutoff is not None:
            require_timestamp(knowledge_cutoff, "knowledge_cutoff")
        sources: dict[str, Evidence] = {}
        for evidence in candidates:
            if knowledge_cutoff is not None and evidence.recorded_at > knowledge_cutoff:
                continue
            if sources.setdefault(evidence.id, evidence) != evidence:
                raise ValueError(f"Conflicting candidate ID: {evidence.id}")
        leads = {source: rank for rank, source in enumerate(sources)}
        grounded = [fact for fact in facts if all(source in sources for source in fact.evidence_ids)]
        if arm == "latest":
            selection = select_latest(
                grounded, as_of, query=query, subject=subject, attribute=attribute,
                leads=leads, fact_limit=fact_limit,
            )
        elif arm == "duetmem":
            selection = select_knowledge(
                _versions(grounded), query, as_of=as_of,
                context=context_values(context) if context is not None else {},
                leads=leads, subject=subject, attribute=attribute, kind=kind,
                query_object=query_object, fact_limit=fact_limit,
            )
        else:
            selection = Selection()
        return assemble(
            _bundles(selection, sources), tuple(sources.values()),
            unsupported=selection.unsupported, token_budget=token_budget,
            count_tokens=self.count_tokens,
        )

    def recall(
        self,
        bank_id: str,
        query: str,
        *,
        as_of: datetime,
        context: Mapping[str, str] | None = None,
        goal: str | None = None,
        constraints: Mapping[str, str] | None = None,
        environment: Mapping[str, str] | None = None,
        subject: str | None = None,
        attribute: str | None = None,
        kind: str | None = None,
        query_object: str | None = None,
        time_range: tuple[datetime, datetime] | None = None,
        evidence_limit: int = 8,
        fact_limit: int = 8,
        policy_limit: int = 4,
        event_limit: int = 8,
        history_limit: int = 2,
        token_budget: int | None = None,
        routes: frozenset[str] = ROUTES,
        failure_limit: int = 2,
    ) -> Recall:
        """Select events, facts effective at as_of, usable policies and citing evidence.

        time_range is the period the query asks about. environment gives the
        current tool versions. evidence_limit caps search hits, and sources of
        returned records are included in addition. token_budget caps the size
        of the result as render writes it.
        """
        require_text(bank_id, "bank_id")
        _validate_recall(query, as_of, token_budget)
        for name, value in (
            ("evidence_limit", evidence_limit), ("fact_limit", fact_limit),
            ("policy_limit", policy_limit), ("event_limit", event_limit),
            ("history_limit", history_limit),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if type(failure_limit) is not int or failure_limit < 1:
            raise ValueError("failure_limit must be a positive integer")
        if time_range is not None:
            start, end = time_range
            require_timestamp(start, "time_range start")
            require_timestamp(end, "time_range end")
            if end < start:
                raise ValueError("time_range must not end before it starts")
        explicit = context_values(constraints) if constraints is not None else {}
        request = context_values(context) if context is not None else {}
        request.update(explicit)
        surroundings = context_values(environment) if environment is not None else {}
        searching = query.strip() and (evidence_limit or event_limit)
        embedding = self.embed(query) if self.embed and searching else None
        pool = 4 if self.rerank else 1

        with self.store.read_snapshot() as store:
            events = self._best(
                query,
                store.search_events(
                    bank_id, query, embedding, event_limit * pool,
                    as_of=as_of, time_range=time_range, routes=routes,
                ),
                _event_text, event_limit,
            )
            matches = self._best(
                query,
                store.search_evidence(bank_id, query, embedding, evidence_limit * pool, as_of=as_of),
                lambda item: item.text, evidence_limit,
            )
            leads = {item.id: position for position, item in enumerate(matches)}
            for position, event in enumerate(events):
                for source in event.evidence_ids:
                    leads[source] = min(position, leads.get(source, position))

            versions = store.fact_versions(bank_id)
            effective = select_applicable(versions, as_of, request)
            selection = select_knowledge(
                versions, query, as_of=as_of, context=request, leads=leads,
                subject=subject, attribute=attribute, kind=kind, query_object=query_object,
                history_limit=history_limit, fact_limit=fact_limit,
            )
            source_ids = [source for pair in selection.pairs for fact in pair
                          if fact is not None for source in fact.evidence_ids]
            source_ids.extend(selection.evidence_ids)

            policies, candidates = [], []
            policy_sources = {}
            if goal and policy_limit:
                applicable = []
                for policy in store.policies(bank_id, goal):
                    if not policy.conditions.items() <= request.items():
                        continue
                    if any(explicit.get(key, value) != value for key, value in policy.effects.items()):
                        continue
                    required = []
                    if policy.requires_fact is not None:
                        requirement = policy.requires_fact
                        required = effective.get(requirement.key, [])
                        if {fact.value for fact in required} != {requirement.value}:
                            continue
                    applicable.append((policy, required))
                uses = store.outcomes(bank_id, [policy.id for policy, _ in applicable], as_of)
                standing = {
                    policy.id: assess(uses.get(policy.id, ()), surroundings, failure_limit)
                    for policy, _ in applicable
                }
                # Only a successor that applies to this request and works here
                # stands in for the policy it revises.
                replaced = {
                    policy.supersedes for policy, _ in applicable
                    if standing[policy.id].status == "active"
                }
                applicable.sort(key=lambda item: standing[item[0].id].score, reverse=True)
                for policy, required in applicable:
                    grade = standing[policy.id]
                    if policy.id in replaced or grade.status == "suspended":
                        continue
                    # Untested here means offered for a trial and not as advice.
                    chosen = policies if grade.status == "active" else candidates
                    if len(chosen) == policy_limit:
                        continue
                    chosen.append(policy)
                    cited = [*policy.evidence_ids, *(source for fact in required for source in fact.evidence_ids)]
                    if grade.verified_by is not None:
                        cited.append(grade.verified_by)
                    policy_sources[policy.id] = tuple(dict.fromkeys(cited))
                    source_ids.extend(cited)

            source_ids.extend(source for event in events for source in event.evidence_ids)
            sources = store.get_evidence(bank_id, list(dict.fromkeys(source_ids)))

        evidence_by_id = {item.id: item for item in (*sources, *matches)}
        raw_evidence = tuple(dict.fromkeys((*selection.evidence_ids, *(item.id for item in matches))))
        return assemble(
            _bundles(selection, evidence_by_id),
            tuple(evidence_by_id[source] for source in raw_evidence if source in evidence_by_id),
            policies=policies, candidates=candidates, events=events, related_evidence=sources,
            policy_evidence={policy: tuple(evidence_by_id[source] for source in ids if source in evidence_by_id)
                             for policy, ids in policy_sources.items()},
            unsupported=selection.unsupported, token_budget=token_budget, count_tokens=self.count_tokens,
        )
