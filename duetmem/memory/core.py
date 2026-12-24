import re
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import asdict, replace
from datetime import datetime
from itertools import zip_longest

from .arithmetic import arithmetic_spec, inventory_aliases, rank_operand_sources
from .assemble import _ranked_anchor_pairs, assemble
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
from .query import plan_query
from .render import render
from .select import (
    FIRSTHAND_SEARCH_ROLES,
    Selection,
    firsthand_query,
    personalization_events,
    personalization_neighbors,
    personalization_seeds,
    personalization_source_ids,
    rank_facts,
    select_applicable,
    select_knowledge,
    select_latest,
)
from ..store import ROUTES, PostgresStore


_MULTI_EVIDENCE = frozenset({"aggregate", "quantity_compare", "temporal_relation", "temporal_order"})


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


def _merge_hits(groups: Sequence[Sequence[Evidence]], limit: int) -> tuple[Evidence, ...]:
    """Interleave anchors before filling with the whole-query hit list."""
    if limit == 0:
        return ()
    ranked = {}
    for candidates in zip_longest(*groups):
        for item in candidates:
            if item is not None:
                ranked.setdefault(item.id, item)
            if len(ranked) == limit:
                return tuple(ranked.values())
    return tuple(ranked.values())


def _spread_sessions(items: Sequence[Evidence]) -> tuple[Evidence, ...]:
    leaders, remaining = {}, []
    for item in items:
        if item.session_id in leaders:
            remaining.append(item)
        else:
            leaders[item.session_id] = item
    return (*leaders.values(), *remaining)


def _prefer_named_anchor(anchor: str, items: Sequence[Evidence]) -> tuple[Evidence, ...]:
    terms = re.findall(r"\w+", anchor.casefold())
    if terms and terms[0] in {"the", "my", "our", "your", "its", "his", "her", "their"}:
        terms = terms[1:]
    distinct = tuple(dict.fromkeys(items))
    if not terms:
        return distinct
    phrase = " " + " ".join(terms) + " "
    return tuple(sorted(
        distinct,
        key=lambda item: phrase in (" " + " ".join(re.findall(r"\w+", item.text.casefold())) + " "),
        reverse=True,
    ))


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
        include_procedures: bool = True,
    ) -> Ingested:
        """Read conversation turns into events, knowledge and procedures.

        Original turns commit before model calls. Derived records are atomic
        per segment. A failed extraction leaves its turns searchable and the
        segment retryable. retry_refused repairs rejected records only.
        Disable include_procedures for knowledge-only runs in a fresh bank.
        """
        require_text(bank_id, "bank_id")
        if self.complete is None:
            raise ValueError("ingest needs a language model")
        if type(minimum_support) is not int or minimum_support < 2:
            raise ValueError("minimum_support must be an integer of at least two")
        if type(attempts) is not int or attempts < 1:
            raise ValueError("attempts must be a positive integer")
        if type(include_procedures) is not bool:
            raise ValueError("include_procedures must be boolean")
        records = tuple(evidence)
        partitioned = segments(records, max_chars)
        if records:
            self.store.retain(bank_id, records, (), (), {})
        stored, decisions, refused = 0, [], []
        for segment in partitioned:
            name = segment_id(segment)
            state = self.store.segment(bank_id, name)
            if state is None:
                number, outstanding = 1, ()
            elif retry_refused and state[1]:
                number, outstanding = state[0] + 1, state[1]
                if not include_procedures and all(item.kind == "procedure" for item in outstanding):
                    continue
            else:
                continue
            text = " ".join(item.text for item in segment)
            embedding = self.embed(text) if self.embed else None
            related = self.store.search_events(
                bank_id, text, embedding, 8, routes=frozenset({"keyword", "vector"})
            )
            procedures = self.store.policies(bank_id) if include_procedures else ()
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
                include_procedures=include_procedures,
            )
            for _ in range(attempts):
                try:
                    extraction = parse_extraction(
                        self.complete(request), segment, related, procedures, number, outstanding,
                        include_procedures=include_procedures,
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

    def recall_episodic_evidence(
        self,
        bank_id: str,
        query: str,
        *,
        asked_at: datetime,
        exclude_ids: Collection[str] = (),
        token_budget: int | None = None,
        prefer_firsthand: bool = True,
    ) -> tuple[Evidence, ...]:
        """Read up to four new, whole original turns for an episodic evidence gap."""
        require_text(bank_id, "bank_id")
        _validate_recall(query, asked_at, token_budget)
        if not query.strip() or token_budget == 0:
            return ()
        embedding = self.embed(query) if self.embed else None
        with self.store.read_snapshot() as store:
            candidates = store.search_evidence(bank_id, query, embedding, 16, as_of=asked_at)
        seen = set(exclude_ids)
        fresh = []
        for item in candidates:
            if item.id not in seen and item.recorded_at <= asked_at:
                fresh.append(item)
                seen.add(item.id)
        ranked = self._best(query, fresh, lambda item: item.text, len(fresh))
        if prefer_firsthand:
            ranked = sorted(ranked, key=lambda item: item.role not in FIRSTHAND_SEARCH_ROLES)
        kept: tuple[Evidence, ...] = ()
        for item in ranked:
            proposed = (*kept, item)
            excerpt = Recall((), (), proposed, bundles=(), raw_evidence=proposed)
            if token_budget is None or self.count_tokens(render(excerpt)) <= token_budget:
                kept = proposed
                if len(kept) == 4:
                    break
        return kept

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
        anchor_groups: Sequence[Sequence[str]] = (),
        group_evidence: bool = False,
    ) -> Recall:
        """Replay a caller-supplied, ranked snapshot without searching or using a model.

        Supply extracted claims to latest and versions from the same observations
        to duetmem. FactWrite inputs to duetmem are also accepted for controlled
        fixtures and are interpreted as accepted facts. The caller constructs
        the snapshot from a single bank and the visible history before writing.
        Pass ranked candidate IDs for each of two query anchors if available.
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
        pinned = []
        if anchor_groups:
            if len(anchor_groups) != 2:
                raise ValueError("anchor_groups must provide exactly two ranked groups")
            candidate_ids = {item.id for item in candidates}
            for group in anchor_groups:
                if isinstance(group, (str, bytes)) or any(
                    not isinstance(item_id, str) or item_id not in candidate_ids for item_id in group
                ):
                    raise ValueError("Each anchor group must contain IDs from the candidate pool")
                pinned.append(tuple(sources[item_id] for item_id in dict.fromkeys(group) if item_id in sources))
        leads = {source: rank for rank, source in enumerate(sources)}
        grounded = [fact for fact in facts if all(source in sources for source in fact.evidence_ids)]
        raw_pool = tuple(sources.values())
        plan = plan_query(query, asked_at=knowledge_cutoff or as_of)
        if arm == "latest":
            selection = select_latest(
                grounded, as_of, query=query, subject=subject, attribute=attribute,
                leads=leads, fact_limit=fact_limit,
            )
        elif arm == "duetmem":
            personal_leads = None
            if plan.intent == "personalize":
                seeds = personalization_seeds(raw_pool, query)
                nearby_ids = {item.id for item in personalization_neighbors(raw_pool, seeds)}
                personal_ids = personalization_source_ids(raw_pool, query) | nearby_ids
                personal_leads = {source: leads[source] for source in personal_ids}
            selection = select_knowledge(
                _versions(grounded), query, as_of=as_of,
                context=context_values(context) if context is not None else {},
                leads=leads, subject=subject, attribute=attribute, kind=kind,
                query_object=query_object, fact_limit=fact_limit, personalization_leads=personal_leads,
            )
        else:
            selection = Selection()
        return assemble(
            _bundles(selection, sources), raw_pool,
            unsupported=selection.unsupported, token_budget=token_budget,
            count_tokens=self.count_tokens,
            raw_first=4 if plan.intent in _MULTI_EVIDENCE else 2 if plan.intent == "personalize" else 0,
            anchor_groups=pinned,
            anchor_labels=plan.subqueries if group_evidence and len(plan.subqueries) == len(pinned) else (),
        )

    def recall(
        self,
        bank_id: str,
        query: str,
        *,
        as_of: datetime | None = None,
        asked_at: datetime | None = None,
        context: Mapping[str, str] | None = None,
        goal: str | None = None,
        constraints: Mapping[str, str] | None = None,
        environment: Mapping[str, str] | None = None,
        subject: str | None = None,
        attribute: str | None = None,
        kind: str | None = None,
        query_object: str | None = None,
        time_range: tuple[datetime, datetime] | None = None,
        evidence_limit: int | None = None,
        fact_limit: int = 8,
        policy_limit: int = 4,
        event_limit: int = 8,
        history_limit: int = 2,
        token_budget: int | None = None,
        routes: frozenset[str] = ROUTES,
        failure_limit: int = 2,
        trace: dict | None = None,
        cover_anchors: bool = False,
        group_evidence: bool = False,
    ) -> Recall:
        """Select events, facts effective at as_of, usable policies and citing evidence.

        asked_at limits what evidence was visible. Explicit as_of overrides
        the planned effective time. Existing as_of-only calls use it for both
        times. evidence_limit caps supplementary original turns. trace, when
        supplied, receives retrieval and assembly details for local diagnosis.
        cover_anchors opts into structured query planning and prefers evidence
        for each named anchor within the existing evidence and token budgets.
        group_evidence exposes retained sources by named anchor in working memory.
        """
        require_text(bank_id, "bank_id")
        visible_at = asked_at if asked_at is not None else as_of
        _validate_recall(query, visible_at, token_budget)
        if as_of is not None:
            require_timestamp(as_of, "as_of")
        plan = plan_query(query, asked_at=visible_at, structured=cover_anchors)
        as_of = as_of if as_of is not None else (plan.target_at or visible_at)
        complex_query = plan.intent in _MULTI_EVIDENCE
        personalize = plan.intent == "personalize"
        if evidence_limit is None:
            evidence_limit = 16 if complex_query else 8
        if time_range is None:
            time_range = plan.time_range
        if query_object is None:
            query_object = plan.query_object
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
        request = dict(plan.context or {})
        if context is not None:
            request.update(context_values(context))
        request.update(explicit)
        surroundings = context_values(environment) if environment is not None else {}
        searching = query.strip() and (evidence_limit or event_limit)
        embedding = self.embed(query) if self.embed and searching else None
        pool = 4 if self.rerank else 1
        anchors = plan.subqueries if evidence_limit > 1 else ()
        anchor_vectors = [(anchor, self.embed(anchor) if self.embed else None) for anchor in anchors]
        arithmetic = arithmetic_spec(query, intent=plan.intent, subqueries=plan.subqueries)
        prefer_firsthand = personalize or arithmetic is not None

        with self.store.read_snapshot() as store:
            events = self._best(
                query,
                store.search_events(
                    bank_id, query, embedding, event_limit * pool,
                    as_of=visible_at, time_range=time_range, routes=routes,
                ),
                _event_text, event_limit,
            )
            requests = [("anchor", terms, vector) for terms, vector in anchor_vectors]
            if not anchors and time_range is not None and "time" in routes and evidence_limit > 1:
                # A later message may describe an earlier event, so a date
                # lane supplements the unrestricted search.
                requests.append(("time", query, embedding))
            requests.append(("query", query, embedding))
            sources_by_query = []
            groups = []
            anchor_groups = []
            firsthand_leads = ()
            spread = plan.intent in {"aggregate", "quantity_compare"}
            for channel, terms, vector in requests:
                limit = evidence_limit if channel == "query" else min(4, evidence_limit)
                candidate_limit = limit * max(pool, 2 if spread else 1)
                search_options = {"time_range": time_range} if channel == "time" else {}
                before_rank = tuple(store.search_evidence(
                    bank_id, terms, vector, candidate_limit, as_of=visible_at, **search_options,
                ))
                cover_lane = cover_anchors and channel == "anchor"
                rank_limit = len(before_rank) if spread or cover_lane else limit
                after_rank = self._best(terms, before_rank, lambda item: item.text, rank_limit)
                selected = _spread_sessions(after_rank)[:limit] if spread else after_rank[:limit]
                firsthand_trace = None
                if prefer_firsthand and limit and (channel == "anchor" or (channel == "query" and not anchors)):
                    topical = firsthand_query(terms)
                    if arithmetic is not None and (extra_terms := inventory_aliases(arithmetic)):
                        topical = f"{topical} {extra_terms}".strip()
                    if topical:
                        source_limit = min(limit, 4)
                        search_limit = source_limit * max(pool, 4 if arithmetic is not None else 2)
                        found = store.search_evidence(
                            bank_id, topical, vector, search_limit, as_of=visible_at,
                            roles=FIRSTHAND_SEARCH_ROLES,
                        )
                        ranked = self._best(terms, found, lambda item: item.text, len(found))
                        if arithmetic is not None and channel == "query" and vector is None and len(
                            {item.session_id for item in ranked}
                        ) < min(source_limit, 2):
                            # An open count can use different names in each
                            # session. Backfill from the original lexical terms
                            # but still restrict authorship.
                            extra = store.search_evidence(
                                bank_id, terms, None, search_limit, as_of=visible_at,
                                roles=FIRSTHAND_SEARCH_ROLES,
                            )
                            ranked = tuple(dict.fromkeys((*ranked, *extra)))
                            found = tuple(dict.fromkeys((*found, *extra)))
                        if arithmetic is not None:
                            ranked = rank_operand_sources(arithmetic, terms, ranked)
                        first = (_spread_sessions(ranked) if spread else ranked)[:source_limit]
                        firsthand_trace = ("firsthand", topical, found, ranked, first)
                        if channel == "anchor":
                            selected = tuple(dict.fromkeys((*first[:2], *selected, *first)))[:limit]
                        else:
                            firsthand_leads = first
                if cover_lane:
                    selected = _prefer_named_anchor(terms, (*selected, *after_rank))[:limit]
                sources_by_query.append((channel, terms, before_rank, after_rank, selected))
                if firsthand_trace is not None:
                    sources_by_query.append(firsthand_trace)
                groups.append(selected)
                if channel == "anchor":
                    anchor_groups.append(selected)
            if anchor_groups:
                # A shared hit should not consume an anchor's slot and let
                # the unrestricted lane displace its next relevant turn.
                leading = _merge_hits(anchor_groups, len(anchor_groups))
                if cover_anchors and len(anchor_groups) == 2 and all(anchor_groups):
                    leading = _ranked_anchor_pairs(anchor_groups, prefer_distinct=True)[0]
                matches = _merge_hits([(item,) for item in leading] + groups, evidence_limit)
            elif firsthand_leads:
                matches = _merge_hits([(item,) for item in firsthand_leads] + groups, evidence_limit)
            elif spread:
                combined = _merge_hits(groups, sum(map(len, groups)))
                matches = _spread_sessions(combined)[:evidence_limit]
            else:
                matches = _merge_hits(groups, evidence_limit)
            nearby_ids = set()
            personal_leads = None
            if personalize:
                seeds = personalization_seeds(matches, query)
                if seeds and evidence_limit > 1:
                    nearby = store.nearby_user_evidence(
                        bank_id, [item.id for item in seeds], as_of=visible_at,
                    )
                    linked = personalization_neighbors(nearby, seeds)
                    nearby_ids = {item.id for item in linked}
                    already_matched = {item.id for item in matches}
                    new = tuple(item for item in linked if item.id not in already_matched)
                    if new:
                        matches = _merge_hits((seeds[:1], new[:2], matches), evidence_limit)
                    sources_by_query.append(("personal_context", query, nearby, linked, new[:2]))
            leads = {item.id: position for position, item in enumerate(matches)}
            if personalize:
                personal_ids = personalization_source_ids(matches, query) | (nearby_ids & leads.keys())
                events = personalization_events(events, query, personal_ids)
                personal_leads = {source: leads[source] for source in personal_ids}
            for position, event in enumerate(events):
                for source in event.evidence_ids:
                    leads[source] = min(position, leads.get(source, position))
                    if personal_leads is not None:
                        personal_leads[source] = min(position, personal_leads.get(source, position))

            versions = store.fact_versions(bank_id)
            if asked_at is not None:
                source_ids = list(dict.fromkeys(source for fact in versions for source in fact.evidence_ids))
                visible_ids = {item.id for item in store.get_evidence(bank_id, source_ids)
                               if item.recorded_at <= visible_at}
                # SQL calculates ends from successor versions. Recalculate only
                # after removing versions whose evidence was not yet visible.
                versions = _versions([replace(fact, valid_to=None) for fact in versions
                                      if all(source in visible_ids for source in fact.evidence_ids)])
            effective = select_applicable(versions, as_of, request)
            selection = select_knowledge(
                versions, query, as_of=as_of, context=request, leads=leads,
                subject=subject, attribute=attribute, kind=kind, query_object=query_object,
                history_limit=history_limit, fact_limit=fact_limit, personalization_leads=personal_leads,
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
                uses = store.outcomes(bank_id, [policy.id for policy, _ in applicable], visible_at)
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
            sources = tuple(item for item in store.get_evidence(bank_id, list(dict.fromkeys(source_ids)))
                            if item.recorded_at <= visible_at)

        evidence_by_id = {item.id: item for item in (*sources, *matches)}
        raw_evidence = tuple(dict.fromkeys((*(item.id for item in matches), *selection.evidence_ids)))
        result = assemble(
            _bundles(selection, evidence_by_id),
            tuple(evidence_by_id[source] for source in raw_evidence if source in evidence_by_id),
            policies=policies, candidates=candidates, events=events, related_evidence=sources,
            policy_evidence={policy: tuple(evidence_by_id[source] for source in ids if source in evidence_by_id)
                             for policy, ids in policy_sources.items()},
            unsupported=selection.unsupported, token_budget=token_budget, count_tokens=self.count_tokens,
            raw_first=4 if complex_query else 2 if personalize else 1 if time_range is not None else 0,
            anchor_groups=anchor_groups,
            anchor_labels=anchors if group_evidence else (),
            prefer_distinct_anchors=cover_anchors,
        )
        if trace is not None:
            included = {item.id for item in result.evidence}
            merged = {item.id for item in matches}
            trace.update(
                intent=plan.intent, asked_at=visible_at, target_at=as_of, time_range=time_range,
                candidates=matches,
                retrieval=tuple({"route": channel, "query": terms, "before_rerank": tuple(item.id for item in before),
                                 "after_rerank": tuple(item.id for item in after),
                                 "selected": tuple(item.id for item in selected)}
                                for channel, terms, before, after, selected in sources_by_query),
                anchors=tuple(
                    {"query": terms, "before_rerank_ids": tuple(item.id for item in before),
                     "after_rerank_ids": tuple(item.id for item in after),
                     "candidate_ids": tuple(item.id for item in selected),
                     "merged_ids": tuple(item.id for item in selected if item.id in merged),
                     "included_ids": tuple(item.id for item in selected if item.id in included)}
                    for channel, terms, before, after, selected in sources_by_query if channel == "anchor"
                ),
                event_ids=tuple(event.id for event in events),
                selected_facts=tuple(fact for fact, _ in selection.pairs),
                included_evidence_ids=tuple(item.id for item in result.evidence),
                included_sessions=tuple(dict.fromkeys(item.session_id for item in result.evidence)),
                included_facts=result.facts, bundle_count=len(result.bundles),
                dropped=result.dropped, unsupported=result.unsupported,
            )
        return result
