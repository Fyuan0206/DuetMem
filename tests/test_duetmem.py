import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from datetime import UTC, datetime
from threading import Barrier
from uuid import uuid4

from duetmem import (
    DuetMem,
    Event,
    Evidence,
    FactRequirement,
    FactVersion,
    FactWrite,
    Observation,
    Outcome,
    Policy,
    PostgresStore,
    Refusal,
    render,
)
from duetmem.memory.assemble import assemble
from duetmem.memory.extract import extraction_prompt, parse_extraction, segment_id, segments
from duetmem.memory.procedure import assess
from duetmem.memory.query import plan_query
from duetmem.memory.revision import decide_update, target_scopes


MAY_25 = datetime(2023, 5, 25, tzinfo=UTC)
MAY_27 = datetime(2023, 5, 27, tzinfo=UTC)
MAY_29 = datetime(2023, 5, 29, tzinfo=UTC)


def evidence(evidence_id, text, date=MAY_25, role="user"):
    return Evidence(evidence_id, "session", evidence_id, role, text, date)


def editor_observation(
    source_evidence, event_id, value, *, scope=None, source="inferred"
):
    claim = FactWrite(
        "user",
        "editor",
        value,
        source_evidence.recorded_at,
        (source_evidence.id,),
        scope=scope or {},
        kind="preference",
    )
    return Observation(source_evidence.id, event_id, claim, source=source)


class RecallStore:
    def __init__(self, versions, policies, sources, uses=(), hits=()):
        self.versions = versions
        self.saved_policies = policies
        self.sources = {source.id: source for source in sources}
        self.uses = uses
        self.hits = hits

    def read_snapshot(self):
        return nullcontext(self)

    def fact_versions(self, bank_id, as_of=None):
        return self.versions

    def policies(self, bank_id, goal=None):
        return [policy for policy in self.saved_policies if policy.goal == goal]

    def outcomes(self, bank_id, policy_ids, as_of=None):
        first_uses = [
            Outcome(f"{policy.id}:first", policy.id, True, policy.validated_by)
            for policy in self.saved_policies if policy.validated_by
        ]
        history = {}
        for use in (*first_uses, *self.uses):
            if self.sources[use.evidence_id].recorded_at <= as_of:
                history.setdefault(use.policy_id, []).append(use)
        return history

    def get_evidence(self, bank_id, ids):
        return [self.sources[evidence_id] for evidence_id in ids]

    def search_events(self, bank_id, query, embedding, limit, **options):
        return ()

    def search_evidence(self, bank_id, query, embedding, limit, *, as_of, roles=None):
        return list(self.hits[:limit])


class RecallTests(unittest.TestCase):
    def setUp(self):
        self.source = evidence("pref", "I usually use Premiere.")
        self.feedback = evidence("fb", "The Premiere guide worked.", MAY_27, "feedback")
        self.criterion = FactRequirement("user", "editor", "Premiere")
        self.policy = Policy(
            "tutorial",
            "recommend",
            ("Rank Premiere guides first",),
            (self.source.id,),
            conditions={"audience": "self"},
            effects={"editor": "Premiere"},
            requires_fact=self.criterion,
            validated_by=self.feedback.id,
        )
        self.preference = FactVersion(
            "user",
            "editor",
            "Premiere",
            MAY_25,
            (self.source.id,),
            kind="preference",
        )

    def recall(self, versions, policy=None, uses=(), sources=(), query="editor", **overrides):
        chosen_policy = self.policy if policy is None else policy
        store = RecallStore(
            versions, [chosen_policy], [self.source, self.feedback, *sources], uses
        )
        options = {
            "as_of": MAY_29,
            "goal": "recommend",
            "context": {"audience": "self"},
        }
        options.update(overrides)
        return DuetMem(store).recall("bank", query, **options)

    def test_policy_requires_past_feedback_and_compatible_request(self):
        result = self.recall([self.preference], evidence_limit=0)
        self.assertEqual(result.policies, (self.policy,))
        self.assertEqual({item.id for item in result.evidence}, {"pref", "fb"})
        self.assertFalse(self.recall([self.preference], as_of=MAY_25).policies)
        self.assertFalse(self.recall([self.preference], context={}).policies)
        self.assertFalse(
            self.recall([self.preference], constraints={"editor": "DaVinci"}).policies
        )
        candidate = replace(self.policy, validated_by=None)
        untested = self.recall([self.preference], policy=candidate)
        self.assertFalse(untested.policies)
        self.assertEqual(untested.candidates, (candidate,))

    def test_history_and_candidates_bring_their_sources(self):
        former = evidence("old-pref", "I used to edit in iMovie.", MAY_25.replace(day=20))
        earlier = FactVersion(
            "user", "editor", "iMovie", former.recorded_at, (former.id,),
            kind="preference", valid_to=MAY_25,
        )
        candidate = replace(self.policy, validated_by=None)
        result = self.recall(
            [earlier, self.preference], policy=candidate, sources=[former],
            query="Compare my editor choices", evidence_limit=0,
        )
        self.assertEqual((result.history, result.candidates), ((earlier,), (candidate,)))
        self.assertEqual([item.id for item in result.evidence], ["pref", "old-pref"])
        text = render(result)
        self.assertIn(
            "- [tutorial] strategy for recommend when audience=self: 1. Rank Premiere guides first"
            " (sources: pref)",
            text,
        )
        self.assertIn(
            "- [old-pref] session session turn old-pref, 2023-05-20T00:00+00:00, user:"
            " I used to edit in iMovie.",
            text,
        )

    def test_policy_standing_follows_its_uses_in_the_current_environment(self):
        candidate = replace(self.policy, validated_by=None)
        reports = [
            evidence(f"use-{day}", "Result of following the guide.", MAY_25.replace(day=day), "tool")
            for day in (26, 27, 28)
        ]
        worked, failed, failed_again = (
            Outcome(report.id, candidate.id, success, report.id, environment={"premiere": "24"})
            for report, success in zip(reports, (True, False, False))
        )

        def recall(uses, **options):
            return self.recall(
                [self.preference], policy=candidate, uses=uses, sources=reports, **options
            )

        self.assertEqual(recall([worked]).policies, (candidate,))
        self.assertEqual(recall([worked], environment={"premiere": "24"}).policies, (candidate,))
        upgraded = recall([worked], environment={"premiere": "25"})
        self.assertFalse(upgraded.policies)
        self.assertEqual(upgraded.candidates, (candidate,))
        self.assertEqual(recall([worked, failed]).policies, (candidate,))
        suspended = recall([worked, failed, failed_again])
        self.assertFalse(suspended.policies or suspended.candidates)
        self.assertEqual(
            recall([worked, failed, failed_again], as_of=MAY_27).policies, (candidate,)
        )

    def test_reranker_reorders_search_hits_before_the_limit(self):
        hits = [evidence("long", "A long passage about something else."), evidence("short", "Brief.")]
        memory = DuetMem(
            RecallStore([], [], hits, hits=hits),
            rerank=lambda query, texts: [-len(text) for text in texts],
        )
        result = memory.recall("bank", "anything", as_of=MAY_29, evidence_limit=1)
        self.assertEqual([item.id for item in result.evidence], ["short"])

    def test_working_successor_replaces_the_policy_it_supersedes(self):
        successor = replace(
            self.policy, id="tutorial-2", steps=("Rank short Premiere guides first",),
            supersedes=self.policy.id, validated_by=None,
        )
        report = evidence("report", "The short guides worked.", MAY_29, "feedback")
        store = RecallStore(
            [self.preference], [self.policy, successor],
            [self.source, self.feedback, report],
            [Outcome("use", successor.id, True, report.id)],
        )
        options = {"goal": "recommend", "context": {"audience": "self"}}
        before = DuetMem(store).recall("bank", "editor", as_of=MAY_27, **options)
        after = DuetMem(store).recall("bank", "editor", as_of=MAY_29, **options)
        self.assertEqual((before.policies, before.candidates), ((self.policy,), (successor,)))
        self.assertEqual((after.policies, after.candidates), ((successor,), ()))

        # A successor whose required knowledge no longer holds replaces nothing.
        store.saved_policies[1] = replace(
            successor, requires_fact=FactRequirement("user", "editor", "DaVinci")
        )
        blocked = DuetMem(store).recall("bank", "editor", as_of=MAY_29, **options)
        self.assertEqual((blocked.policies, blocked.candidates), ((self.policy,), ()))

    def test_budget_keeps_versions_and_their_sources_together(self):
        earlier = FactVersion(
            "runner", "personal best", "27:12", MAY_25, ("old",), valid_to=MAY_27
        )
        latest = FactVersion("runner", "personal best", "25:50", MAY_27, ("new",))
        sources = [
            evidence("old", "I finished the charity run in 27:12."),
            evidence("new", "I finished the charity run in 25:50 this time.", MAY_27),
        ]
        store = RecallStore([earlier, latest], [], sources, hits=sources[::-1])

        def count(text):
            return len(text.split())

        def recall(query="Compare my 5K times", **options):
            return DuetMem(store, count_tokens=count).recall(
                "bank", query, **{"as_of": MAY_29, **options}
            )

        result = recall()
        self.assertEqual((result.facts, result.history), ((latest,), (earlier,)))
        self.assertEqual([item.id for item in result.evidence], ["new", "old"])
        past = recall("How fast was the 5K?", as_of=MAY_25)
        self.assertEqual((past.facts, past.history), ((earlier,), ()))
        self.assertEqual(recall("What was my previous 5K time?").facts, (earlier,))
        self.assertEqual(recall("What is my current 5K time?").history, ())

        # The budget covers the text as rendered, headings and list marks included.
        whole = count(render(result))
        for budget in range(whole + 1):
            fitted = recall(token_budget=budget)
            self.assertLessEqual(count(render(fitted)), budget)
            if fitted.facts:
                self.assertEqual((fitted.facts, fitted.history), ((latest,), (earlier,)))
                self.assertEqual({item.id for item in fitted.evidence}, {"new", "old"})
            else:
                self.assertFalse(fitted.history)
        self.assertEqual(recall(token_budget=whole), result)
        estimated = DuetMem(store)
        for budget in (9, 40, 80):
            fitted = estimated.recall(
                "bank", "How fast was the 5K?", as_of=MAY_29, token_budget=budget
            )
            self.assertLessEqual(estimated.count_tokens(render(fitted)), budget)

        raw = DuetMem(None, count_tokens=count).recall_from_candidates(
            "bank", "Compare my 5K times", sources[::-1], as_of=MAY_29, arm="raw",
        )
        tight = recall(token_budget=count(render(raw)))
        self.assertEqual((tight.facts, tight.history, tight.bundles), ((), (), ()))
        self.assertEqual((tight.evidence, tight.dropped), (tuple(sources[::-1]), 1))
        self.assertEqual(render(tight), render(raw))

    def test_frozen_arms_share_visible_originals_and_keep_goal_separate(self):
        state = evidence("state", "My 5K best is 25:50.", MAY_25)
        goal = evidence("goal", "My new 5K goal is 24:00.", MAY_27)
        future = evidence("future", "My 5K best is now 23:00.", MAY_29)
        facts = (
            FactWrite("user", "5K best", "25:50", MAY_25, (state.id,), kind="state"),
            FactWrite("user", "5K best", "24:00", MAY_27, (goal.id,), kind="goal"),
            FactWrite("user", "5K best", "23:00", MAY_25, (future.id,), kind="state"),
            FactWrite("user", "5K best", "22:00", MAY_27, ("outside",), kind="state"),
        )
        results = {arm: DuetMem(None).recall_from_candidates(
            "bank", "What is my 5K best?", [goal, state, future], facts,
            as_of=MAY_29, knowledge_cutoff=MAY_27, arm=arm,
        ) for arm in ("raw", "latest", "duetmem")}
        self.assertFalse(results["raw"].facts)
        self.assertEqual([f.value for f in results["latest"].facts], ["24:00"])
        self.assertEqual([f.value for f in results["duetmem"].facts], ["25:50"])
        for result in results.values():
            self.assertEqual({item.id for item in result.evidence}, {"state", "goal"})

    def test_wrong_object_uses_originals_without_asserting_a_false_premise(self):
        turn = evidence("sports", "I play tennis on alternate Sundays.")
        fact = FactWrite("user", "tennis frequency", "every other week", MAY_25, (turn.id,))
        result = DuetMem(None).recall_from_candidates(
            "bank", "How often do I play table tennis?", [turn], [fact],
            as_of=MAY_29, query_object="table tennis",
        )
        self.assertFalse(result.facts)
        self.assertEqual(result.raw_evidence, (turn,))
        self.assertIn("could not be established", " ".join(result.unsupported))

    def test_two_event_question_keeps_hits_for_each_anchor_and_reports_trace(self):
        meeting = evidence("meeting", "The team meeting took place on May 27.", MAY_27)
        workshop = evidence("workshop", "I attended the workshop on May 25.")
        general = evidence("general", "We have weekly meetings.", MAY_27)
        question = "How many days before the team meeting did I attend the workshop?"
        anchors = plan_query(question, asked_at=MAY_29).subqueries
        self.assertEqual(len(anchors), 2)
        hits = {anchors[0]: meeting, anchors[1]: workshop, question: general}

        class AnchoredStore(RecallStore):
            def search_evidence(self, bank_id, query, embedding, limit, *, as_of, roles=None):
                self.last_seen = as_of
                return [hits[query]][:limit]

        store = AnchoredStore([], [], list(hits.values()))
        trace = {}
        result = DuetMem(store).recall(
            "bank", question, asked_at=MAY_29, evidence_limit=2, trace=trace,
        )
        self.assertEqual(store.last_seen, MAY_29)
        self.assertEqual(result.raw_evidence, (meeting, workshop))
        self.assertEqual(trace["candidates"], (meeting, workshop))
        self.assertEqual(trace["included_evidence_ids"], ("meeting", "workshop"))

    def test_two_event_budget_uses_shorter_support_for_the_first_anchor(self):
        long = evidence("long", "Team meeting notes. " * 100)
        brief = evidence("brief", "The team meeting was Monday.")
        workshop = evidence("workshop", "I attended the workshop on Friday.")
        distractor = evidence("distractor", "Our team had a busy week.")
        question = "How many days before the team meeting did I attend the workshop?"
        anchors = plan_query(question, asked_at=MAY_29).subqueries
        hits = {anchors[0]: (long, brief), anchors[1]: (workshop,), question: (distractor,)}

        class AnchoredStore(RecallStore):
            def search_evidence(self, bank_id, query, embedding, limit, *, as_of, roles=None):
                return hits[query][:limit]

        memory = DuetMem(AnchoredStore([], [], [long, brief, workshop, distractor]))
        budget = memory.count_tokens(render(assemble((), (brief, workshop))))
        trace = {}
        recalled = memory.recall("bank", question, asked_at=MAY_29, token_budget=budget, trace=trace)
        self.assertEqual(recalled.raw_evidence, (brief, workshop))
        self.assertEqual([anchor["included_ids"] for anchor in trace["anchors"]],
                         [("brief",), ("workshop",)])
        self.assertLessEqual(memory.count_tokens(render(recalled)), budget)

    def test_shared_anchor_hit_does_not_displace_the_other_anchor_candidate(self):
        general = evidence("general", "We plan team meetings and workshops.")
        workshop = evidence("workshop", "I attended the workshop on Friday.")
        unrelated = evidence("unrelated", "The team bought new furniture.")
        question = "How many days before the team meeting did I attend the workshop?"
        anchors = plan_query(question, asked_at=MAY_29).subqueries
        hits = {anchors[0]: (general,), anchors[1]: (general, workshop), question: (unrelated,)}

        class AnchoredStore(RecallStore):
            def search_evidence(self, bank_id, query, embedding, limit, *, as_of, roles=None):
                return hits[query][:limit]

        memory = DuetMem(AnchoredStore([], [], [general, workshop, unrelated]))
        recalled = memory.recall("bank", question, asked_at=MAY_29, evidence_limit=2)
        self.assertEqual(recalled.raw_evidence, (general, workshop))

    def test_target_date_is_distinct_from_when_a_fact_was_learned(self):
        late = evidence("late-note", "My May score was 25:50.", MAY_27)
        future = evidence("future-note", "I later corrected that score to 24:00.", MAY_29)
        old = FactVersion("user", "5K score", "25:50", MAY_25, (late.id,), kind="state", valid_to=MAY_25.replace(hour=12))
        newer = FactVersion("user", "5K score", "24:00", MAY_25.replace(hour=12), (future.id,), kind="state")
        memory = DuetMem(RecallStore([old, newer], [], [late, future]))
        recalled = memory.recall(
            "bank", "What was my 5K score on 2023-05-25?", asked_at=MAY_27,
            subject="user", attribute="5K score", evidence_limit=0,
        )
        self.assertEqual([version.value for version in recalled.facts], ["25:50"])
        self.assertEqual(recalled.evidence, (late,))

    def test_aggregate_prioritizes_top_hits_from_distinct_sessions(self):
        first = evidence("first", "I picked up a jacket.")
        duplicate_session = evidence("second", "The jacket was for winter.")
        another = replace(evidence("third", "I returned a pair of boots."), session_id="other")
        hits = (first, duplicate_session, another)
        result = DuetMem(RecallStore([], [], hits, hits=hits)).recall(
            "bank", "How many items of clothing did I pick up or return?",
            asked_at=MAY_29, evidence_limit=2,
        )
        self.assertEqual(result.raw_evidence, (first, another))

    def test_aggregate_keeps_diversity_across_the_full_reranked_pool(self):
        repeated = tuple(evidence(str(index), f"Detail {index} about my jacket.") for index in range(5))
        other = replace(evidence("boots", "I returned a pair of boots."), session_id="other")
        hits = (*repeated, other)
        store = RecallStore([], [], hits, hits=hits)
        result = DuetMem(store, rerank=lambda query, texts: list(range(len(texts), 0, -1))).recall(
            "bank", "How many items of clothing did I pick up or return?",
            asked_at=MAY_29, evidence_limit=2,
        )
        self.assertEqual(result.raw_evidence, (repeated[0], other))

    def test_scoped_update_takes_precedence_and_blocks_stale_policy(self):
        scoped = replace(self.preference, value="DaVinci", scope={"project": "work"})
        result = self.recall(
            [self.preference, scoped], context={"audience": "self", "project": "work"}
        )
        self.assertEqual(result.facts, (scoped,))
        self.assertFalse(result.policies)
        self.assertEqual(
            self.recall([self.preference, scoped]).facts, (self.preference,)
        )


class RevisionTests(unittest.TestCase):
    def test_inferred_revision_ignores_old_events_and_duplicate_paraphrases(self):
        current = FactVersion(
            "user", "editor", "Premiere", MAY_25, ("current",), kind="preference"
        )
        stale_source = evidence(
            "stale", "An old DaVinci mention.", MAY_25.replace(day=24)
        )
        first_source = evidence("first", "The user opened DaVinci.", MAY_27)
        paraphrase_source = evidence(
            "summary", "Summary: the user tried DaVinci.", MAY_27
        )
        distinct_source = evidence(
            "second", "The user edited another video in DaVinci.", MAY_29
        )
        old = editor_observation(stale_source, "old", "DaVinci")
        first = editor_observation(first_source, "event-a", "DaVinci")
        paraphrase = editor_observation(paraphrase_source, "event-a", "DaVinci")
        independent = editor_observation(distinct_source, "event-b", "DaVinci")

        pending = decide_update(paraphrase, current, [old, first, paraphrase], 2)
        self.assertEqual((pending.status, pending.support), ("pending", 1))
        revised = decide_update(
            independent, current, [old, first, paraphrase, independent], 2
        )
        self.assertEqual((revised.status, revised.support), ("revised", 2))
        self.assertNotIn(stale_source.id, revised.evidence_ids)
        self.assertIn(distinct_source.id, revised.evidence_ids)

    def test_inferred_tie_stays_pending_and_contradictory_event_is_not_support(self):
        sources = [
            evidence(str(index), f"Editor claim {index}", MAY_27) for index in range(6)
        ]
        premiere = [
            editor_observation(sources[i], f"event-{i}", "Premiere") for i in range(2)
        ]
        davinci = [
            editor_observation(sources[i], f"event-{i}", "DaVinci") for i in range(2, 4)
        ]
        mixed = [
            editor_observation(sources[i], "ambiguous", value)
            for i, value in zip(range(4, 6), ("Premiere", "DaVinci"))
        ]
        candidates = [*premiere, *davinci, *mixed]

        tied = decide_update(davinci[-1], None, candidates, 2)
        self.assertEqual((tied.status, tied.support), ("pending", 2))
        conflicting_event = decide_update(mixed[-1], None, mixed, 2)
        self.assertEqual(
            (conflicting_event.status, conflicting_event.support), ("pending", 0)
        )


    def test_value_seen_in_two_situations_changes_the_scope_they_share(self):
        current = FactVersion(
            "user", "editor", "Premiere", MAY_25, ("current",), kind="preference"
        )
        work, work_again, hobby = (
            editor_observation(
                evidence(name, f"Edited in DaVinci for {project}.", MAY_27), name, "DaVinci",
                scope={"project": project, "device": "laptop"},
            )
            for name, project in (("work-a", "work"), ("work-b", "work"), ("hobby", "hobby"))
        )
        same_situation = [work, work_again]
        self.assertEqual(target_scopes(work_again, same_situation), [work.claim.scope])

        mixed = [work, hobby]
        shared = {"device": "laptop"}
        self.assertEqual(target_scopes(hobby, mixed), [hobby.claim.scope, shared])
        own = decide_update(hobby, None, mixed, 2)
        self.assertEqual((own.status, own.support), ("pending", 1))
        widened = replace(hobby, claim=replace(hobby.claim, scope=shared))
        branch = decide_update(widened, None, mixed, 2)
        self.assertEqual((branch.status, branch.support, branch.scope), ("confirmed", 2, shared))
        self.assertEqual(set(branch.evidence_ids), {"work-a", "hobby"})

        # A different value in a narrower situation is an exception, not a rival.
        exception = editor_observation(
            evidence("travel", "Edited in iMovie while travelling.", MAY_27), "travel", "iMovie",
            scope={"device": "laptop", "place": "abroad"},
        )
        general = replace(hobby, claim=replace(hobby.claim, scope={}))
        default = decide_update(general, current, [*mixed, exception], 2)
        self.assertEqual((default.status, default.support), ("revised", 2))


class ProcedureTests(unittest.TestCase):
    def test_standing_counts_only_uses_in_a_compatible_environment(self):
        def use(name, success, version):
            return Outcome(name, "policy", success, name, environment={"tool": version})

        uses = [use("a", True, "1"), use("b", False, "2"), use("c", False, "2")]
        self.assertEqual(assess([], {}, 2).status, "candidate")
        self.assertEqual(assess(uses, {"tool": "1"}, 2).status, "active")
        self.assertEqual(assess(uses, {"tool": "1"}, 2).verified_by, "a")
        self.assertEqual(assess(uses, {"tool": "2"}, 2).status, "suspended")
        self.assertEqual(assess(uses, {"tool": "3"}, 2).status, "candidate")
        self.assertEqual(assess(uses, {}, 2).status, "suspended")
        self.assertEqual(assess([*uses, use("d", True, "2")], {}, 2).status, "active")


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        self.turns = [
            Evidence("t1", "chat", "1", "user", "Find me editing tutorials for work.", MAY_27),
            Evidence("t2", "chat", "2", "assistant", "You seem to use DaVinci at work.", MAY_27),
            Evidence("t3", "chat", "3", "user", "Yes, those DaVinci guides worked.", MAY_27),
        ]

    def test_segments_break_at_sessions_and_the_size_limit(self):
        other = Evidence("t4", "later", "1", "user", "A new session.", MAY_29)
        parts = segments([*self.turns, other], max_chars=70)
        self.assertEqual([[turn.id for turn in part] for part in parts], [["t1", "t2"], ["t3"], ["t4"]])
        self.assertEqual(segment_id(parts[0]), "chat:1-2")

    def test_reply_becomes_records_and_bad_records_are_refused_alone(self):
        known = Event("earlier/e1", "user", "Exported a work video in DaVinci.", MAY_25, ("x",))
        used = Policy("earlier/p1", "editing resources", ("Ask which editor",), ("x",))
        reply = "<think>{not json}</think>```json\n" + json.dumps({
            "events": [
                {"ref": "e1", "kind": "task", "subject": "user",
                 "summary": "Asked for editing tutorials for work.",
                 "outcome": "The DaVinci guides worked.", "actions": ["Recommended DaVinci guides"],
                 "occurred_at": "last week", "context": {"project": "work"},
                 "entities": ["DaVinci"], "turns": [1, 2, 3]},
                {"ref": "earlier/e1", "turns": [2]},
                {"ref": "e3", "summary": "No subject.", "turns": [1]},
            ],
            "claims": [
                {"event": "e1", "subject": "user", "attribute": "editor", "value": "DaVinci",
                 "kind": "preference", "source": "explicit", "scope": {"project": "work"},
                 "valid_from": "2023-05-20", "turns": [3]},
                {"event": "earlier/e1", "subject": "user", "attribute": "editor",
                 "value": "DaVinci", "kind": "preference", "source": "explicit",
                 "scope": {"project": "work"}, "valid_from": None, "turns": [2]},
                {"event": "missing", "subject": "user", "attribute": "x", "value": "y",
                 "turns": [1]},
                {"subject": "user", "attribute": "videos edited", "value": 3, "turns": [9]},
            ],
            "procedures": [
                {"event": "e1", "policy": None, "kind": "strategy", "goal": "editing resources",
                 "conditions": {"project": "work"}, "effects": {"tool": "DaVinci"},
                 "steps": ["Rank DaVinci guides first"], "recovery": ["Ask which editor"],
                 "requires": {"subject": "user", "attribute": "editor", "value": "DaVinci"},
                 "environment": {"davinci": 19}, "result": "success", "turns": [2, 3]},
                {"event": "e1", "policy": "earlier/p1", "result": "failure", "turns": [2]},
                {"policy": "unknown", "result": "success", "turns": [3]},
            ],
        }) + "\n```"
        found = parse_extraction(reply, self.turns, [known], [used])

        (event,) = found.events
        self.assertEqual((event.id, event.kind, event.occurred_at), ("chat:1-3/e1", "task", None))
        self.assertEqual((event.evidence_ids, event.recorded_at), (("t1", "t2", "t3"), MAY_27))
        self.assertEqual(found.retold, {"earlier/e1": ("t2",)})
        stated, retelling = found.observations
        self.assertEqual((stated.event_id, stated.source), (event.id, "explicit"))
        self.assertEqual(stated.claim.valid_from, datetime(2023, 5, 20, tzinfo=UTC))
        # The assistant's turn cannot make a claim explicit, and a retelling
        # keeps the identity of the experience it repeats.
        self.assertEqual((retelling.event_id, retelling.source), (known.id, "inferred"))
        self.assertEqual(retelling.claim.valid_from, MAY_25)
        (policy,) = found.policies
        self.assertEqual((policy.id, policy.recovery), ("chat:1-3/p1", ("Ask which editor",)))
        self.assertEqual(policy.requires_fact, FactRequirement("user", "editor", "DaVinci"))
        (worked,) = found.outcomes
        self.assertEqual((worked.id, worked.policy_id), ("chat:1-3/p1:t3", policy.id))
        self.assertEqual((worked.success, worked.evidence_id), (True, "t3"))
        self.assertEqual((worked.context, worked.environment), ({"project": "work"}, {"davinci": "19"}))
        self.assertEqual(
            [(item.segment, item.kind) for item in found.refused],
            [("chat:1-3", kind) for kind in ("event", "claim", "claim", "procedure", "procedure")],
        )
        self.assertEqual(found.refused[0].record, {"ref": "e3", "summary": "No subject.", "turns": [1]})
        self.assertIn("unknown turn 9", found.refused[2].reason)
        self.assertIn("procedure earlier/p1 cites no user", found.refused[3].reason)
        with self.assertRaises(ValueError):
            parse_extraction("I could not find anything.", self.turns)

    def test_claims_take_the_time_of_their_event(self):
        known = Event("earlier/e1", "user", "Exported a work video in Premiere.", MAY_25, ("x",))

        def claim(event, attribute, value, turn, kind="state"):
            return {
                "event": event, "subject": "user", "attribute": attribute, "value": value,
                "kind": kind, "source": "explicit", "turns": [turn],
            }

        reply = json.dumps({
            "events": [
                {"ref": "e1", "subject": "user", "summary": "Ran a 5K in 27:12 last year.",
                 "occurred_at": "2022-05-20", "turns": [1]},
                {"ref": "e2", "subject": "user", "summary": "Ran a 5K in 25:50.", "turns": [1]},
                {"ref": "e3", "subject": "user", "summary": "Will run a 10K next month.",
                 "occurred_at": "2023-06-20", "turns": [3]},
            ],
            "claims": [
                claim("e1", "5K best", "27:12", 1),
                claim("e2", "5K best", "25:50", 1),
                claim("e3", "next race", "10K", 3, "goal"),
                claim("earlier/e1", "editor", "Premiere", 3, "preference"),
            ],
            "procedures": [],
        })
        found = parse_extraction(reply, self.turns, [known])
        self.assertFalse(found.refused)
        # An earlier value keeps its own time, a plan holds from when it was
        # stated, and an old experience named directly keeps its date.
        self.assertEqual(
            [item.claim.valid_from for item in found.observations],
            [datetime(2022, 5, 20, tzinfo=UTC), MAY_27, MAY_27, MAY_25],
        )
        self.assertEqual(found.observations[3].event_id, known.id)

    def test_repair_pass_adds_no_more_than_was_refused(self):
        refused = [Refusal("chat:1-3", "claim", {"subject": "user"}, "attribute must be text")]
        request = extraction_prompt(self.turns, refused=refused)
        self.assertIn('- claim | {"subject": "user"} | attribute must be text', request)
        self.assertNotIn("refused", extraction_prompt(self.turns))

        stated = {
            "subject": "user", "attribute": "editor", "value": "DaVinci", "kind": "preference",
            "source": "explicit", "turns": [3],
        }
        reply = json.dumps({
            "events": [{"ref": "e1", "subject": "user", "summary": "Asked again.", "turns": [1]}],
            "claims": [stated, {**stated, "attribute": "tool"}],
            "procedures": [{"policy": None, "goal": "edit", "steps": ["Open it"], "turns": [1]}],
        })
        found = parse_extraction(reply, self.turns, number=2, repairing=refused)
        self.assertEqual([item.id for item in found.observations], ["chat:1-3~2/c1"])
        self.assertFalse(found.events or found.policies or found.refused)

    def test_prompt_shows_related_memory_for_reuse(self):
        known = Event("earlier/e1", "user", "Exported a work video in DaVinci.", MAY_25, ("x",))
        fact = FactWrite("user", "editor", "Premiere", MAY_25, ("x",), kind="preference")
        guess = replace(fact, value="DaVinci", scope={"project": "work"})
        request = extraction_prompt(self.turns, [known], [fact], [guess])
        self.assertIn("[2] assistant: You seem to use DaVinci at work.", request)
        self.assertIn("- earlier/e1 | 2023-05-25 | Exported a work video in DaVinci.", request)
        self.assertIn("- user | editor | preference | {} | Premiere", request)
        self.assertIn('- user | editor | preference | {"project": "work"} | DaVinci', request)


@unittest.skipUnless(
    os.environ.get("DUETMEM_TEST_DSN"), "set DUETMEM_TEST_DSN to test PostgreSQL"
)
class PostgresTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import psycopg
        from psycopg import sql
        from psycopg.conninfo import make_conninfo

        dsn = os.environ["DUETMEM_TEST_DSN"]
        schema = f"duetmem_test_{uuid4().hex}"
        identifier = sql.Identifier(schema)
        with psycopg.connect(dsn) as conn:
            conn.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))

        def drop_schema():
            with psycopg.connect(dsn) as conn:
                conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))

        cls.addClassCleanup(drop_schema)
        cls.dsn = make_conninfo(dsn, options=f"-c search_path={schema},public")
        PostgresStore(cls.dsn).initialize()

    def setUp(self):
        self.bank = str(uuid4())
        self.store = PostgresStore(self.dsn)
        self.memory = DuetMem(self.store)

    def test_malformed_model_reply_leaves_all_originals_available_for_retry(self):
        first = evidence("first", "I ran a 5K.")
        second = replace(evidence("second", "The workshop was useful."), session_id="second")
        calls = []
        memory = DuetMem(self.store, complete=lambda prompt: calls.append(prompt) or "{}")
        with self.assertRaisesRegex(ValueError, "must be present as an array"):
            memory.ingest(self.bank, (first, second), include_procedures=False)
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.store.get_evidence(self.bank, [first.id, second.id]), (first, second))
        self.assertIsNone(self.store.segment(self.bank, segment_id((first,))))
        self.assertEqual(self.store.search_evidence(self.bank, "workshop", None, 8), (second,))
        memory.complete = lambda prompt: '{"events": [], "claims": [], "procedures": []}'
        self.assertEqual(memory.ingest(self.bank, (first, second), include_procedures=False).segments, 2)

    def test_evidence_visibility_uses_recorded_time_not_occurred_time(self):
        report = replace(evidence("later-report", "A retrospective workshop report.", MAY_29),
                         occurred_at=MAY_25)
        self.memory.retain(self.bank, evidence=[report])
        self.assertFalse(self.store.search_evidence(self.bank, "workshop", None, 8, as_of=MAY_27))
        self.assertEqual(self.store.search_evidence(self.bank, "workshop", None, 8, as_of=MAY_29), (report,))

    def test_nearby_user_evidence_is_bounded_to_numbered_visible_turns_in_bank(self):
        seed = Evidence("seed", "session", "2", "user", "The workshop was a language exchange.", MAY_27)
        nearby = Evidence("nearby", "session", "0", "user", "I practice French.", MAY_25)
        self.memory.retain(self.bank, evidence=[
            seed, nearby,
            Evidence("assistant", "session", "3", "assistant", "A reply.", MAY_25),
            Evidence("future", "session", "4", "user", "I switched groups.", MAY_29),
            Evidence("far", "session", "9", "user", "I practice German.", MAY_25),
            Evidence("opaque", "session", "an-opaque-id", "user", "A turn with no numeric position.", MAY_25),
            Evidence("other-session", "elsewhere", "3", "user", "I practice Italian.", MAY_25),
        ])
        self.memory.retain(str(uuid4()), evidence=[
            seed, Evidence("other-bank", "session", "3", "user", "Someone else.", MAY_25),
        ])
        self.assertEqual(self.store.nearby_user_evidence(self.bank, [seed.id], as_of=MAY_27), (nearby,))
        self.assertEqual(self.store.nearby_user_evidence(self.bank, [seed.id], as_of=MAY_25), ())

    def test_evidence_role_filter_only_limits_the_requested_search(self):
        firsthand = Evidence("firsthand", "session", "0", "user", "The workshop went well.", MAY_25)
        guide = Evidence("guide", "session", "1", "assistant", "Workshop " * 20, MAY_25)
        future = Evidence("future", "session", "2", "user", "I attended a second workshop.", MAY_29)
        self.memory.retain(self.bank, evidence=[firsthand, guide, future])
        self.assertEqual(self.store.search_evidence(
            self.bank, "workshop", None, 8, as_of=MAY_27, roles=("user",),
        ), (firsthand,))
        self.assertEqual(set(self.store.search_evidence(self.bank, "workshop", None, 8, as_of=MAY_27)),
                         {firsthand, guide})

    def test_scoped_original_search_preserves_late_reports_and_visibility(self):
        report = replace(evidence("reported-later", "I attended the workshop.", MAY_27),
                         occurred_at=MAY_25)
        untimed = evidence("same-day", "The workshop started at nine.")
        outside = evidence("outside", "A second workshop was held.", MAY_27)
        future = replace(evidence("future", "A later mention of that workshop.", MAY_29),
                         occurred_at=MAY_25)
        self.memory.retain(self.bank, evidence=[report, untimed, outside, future])
        trace = {}
        result = self.memory.recall(
            self.bank, "Which workshop did I attend on 2023-05-25?", asked_at=MAY_27, trace=trace,
        )
        self.assertEqual({item.id for item in result.raw_evidence},
                         {"reported-later", "same-day", "outside"})
        timed = next(record for record in trace["retrieval"] if record["route"] == "time")
        self.assertEqual(set(timed["selected"]), {"reported-later", "same-day"})
        unrestricted = self.memory.recall(
            self.bank, "Which workshop did I attend on 2023-05-25?", asked_at=MAY_27,
            routes=frozenset({"keyword"}), trace=trace,
        )
        self.assertEqual({item.id for item in unrestricted.raw_evidence},
                         {"reported-later", "same-day", "outside"})
        self.assertNotIn("time", {record["route"] for record in trace["retrieval"]})

    def test_cached_replay_rebuilds_version_ends_using_only_candidate_evidence(self):
        from evals.knowledge_update.protocol import serialize
        from evals.knowledge_update.replay_bank import project_snapshot

        old = evidence("old", "I prefer Premiere.")
        fresh = evidence("fresh", "I prefer DaVinci now.", MAY_27)
        for turn, value in ((old, "Premiere"), (fresh, "DaVinci")):
            self.memory.observe(self.bank, editor_observation(turn, turn.id, value, source="explicit"), evidence=[turn])
        snapshot = {"question_id": "test", "candidate_source": "native", "candidate_hash": "frozen",
                    "knowledge_cutoff": MAY_29.isoformat(), "candidates": [serialize(old)]}
        projected = project_snapshot(self.store, self.store, self.bank, snapshot)
        self.assertEqual([item["value"] for item in projected["claims"]], ["Premiere"])
        self.assertEqual([item["valid_to"] for item in projected["versions"]], [None])
        self.assertEqual([item.value for item in self.store.fact_versions(self.bank)], ["Premiere", "DaVinci"])

    def test_out_of_order_updates_preserve_history_and_replay(self):
        old = evidence("old", "My charity 5K personal best is 27:12.")
        latest = evidence("new", "My charity 5K personal best is 25:50.", MAY_27)
        new_entry = FactWrite("runner", "personal best", "25:50", MAY_27, (latest.id,))
        old_entry = FactWrite("runner", "personal best", "27:12", MAY_25, (old.id,))
        self.memory.retain(self.bank, evidence=[latest], facts=[new_entry])
        self.memory.retain(self.bank, evidence=[old], facts=[old_entry])
        self.memory.retain(self.bank, evidence=[latest], facts=[new_entry])

        earlier = self.memory.recall(
            self.bank, "personal best", as_of=MAY_25, evidence_limit=0
        )
        latest_result = self.memory.recall(
            self.bank, "Compare personal best times", as_of=MAY_27, evidence_limit=0
        )
        self.assertEqual(
            [(fact.value, fact.valid_to) for fact in earlier.facts], [("27:12", MAY_27)]
        )
        self.assertEqual(earlier.evidence, (old,))
        self.assertEqual([fact.value for fact in latest_result.facts], ["25:50"])
        self.assertEqual([fact.value for fact in latest_result.history], ["27:12"])
        self.assertEqual(latest_result.evidence, (latest, old))
        self.assertEqual(len(self.store.fact_versions(self.bank)), 2)

    def test_cross_bank_references_roll_back_the_batch(self):
        private = evidence("private", "The private code is vermilion.")
        other_bank = str(uuid4())
        self.memory.retain(self.bank, evidence=[private])
        doomed = evidence("doomed", "Obsidian is the second code.", MAY_27, "assistant")
        wrong_bank = FactWrite("user", "code", "vermilion", MAY_25, (private.id,))
        with self.assertRaises(ValueError):
            self.memory.retain(other_bank, evidence=[doomed], facts=[wrong_bank])

        rolled_back = self.memory.recall(other_bank, "obsidian", as_of=MAY_29)
        hidden = self.memory.recall(other_bank, "vermilion", as_of=MAY_29)
        original = self.memory.recall(self.bank, "explain vermilion", as_of=MAY_29)
        self.assertFalse(rolled_back.evidence)
        self.assertFalse(hidden.evidence)
        self.assertEqual(original.evidence, (private,))

    def test_conflict_at_same_effective_time_keeps_merged_evidence(self):
        source = evidence("reported", "My personal best is 25:50.", MAY_27)
        corroboration = evidence("timing", "Official result: 25:50.", MAY_27, "tool")
        disputed = evidence("disputed", "Unofficial result: 25:15.", MAY_27, "tool")
        original = FactWrite("runner", "personal best", "25:50", MAY_27, (source.id,))
        corroborated = replace(original, evidence_ids=(corroboration.id,))
        conflicting = replace(original, value="25:15", evidence_ids=(disputed.id,))
        unrelated = FactWrite("runner", "event", "charity 5K", MAY_27, (disputed.id,))

        self.memory.retain(self.bank, evidence=[source], facts=[original])
        self.memory.retain(self.bank, evidence=[corroboration], facts=[corroborated])
        self.memory.retain(self.bank, facts=[original])
        with self.assertRaises(ValueError):
            self.memory.retain(
                self.bank, evidence=[disputed], facts=[unrelated, conflicting]
            )

        (fact,) = self.store.fact_versions(self.bank)
        self.assertEqual(fact.value, original.value)
        self.assertEqual(fact.evidence_ids, (source.id, corroboration.id))
        self.assertFalse(self.store.get_evidence(self.bank, [disputed.id]))

    def test_candidate_policy_can_be_promoted_only_by_feedback(self):
        note = evidence(
            "note", "The published setup uses the local CLI.", role="assistant"
        )
        feedback = evidence(
            "ok", "I ran those setup steps and they worked.", MAY_27, "feedback"
        )
        candidate = Policy("setup", "configure", ("Use the local CLI",), (note.id,))
        self.memory.retain(self.bank, evidence=[note], policies=[candidate])
        with self.assertRaises(ValueError):
            self.memory.retain(
                self.bank, policies=[replace(candidate, validated_by=note.id)]
            )
        self.assertFalse(
            self.memory.recall(
                self.bank, "setup", as_of=MAY_29, goal="configure"
            ).policies
        )

        verified = replace(candidate, validated_by=feedback.id)
        self.memory.retain(self.bank, evidence=[feedback], policies=[verified])
        self.memory.retain(self.bank, policies=[candidate])
        recalled = self.memory.recall(
            self.bank, "setup", as_of=MAY_29, goal="configure"
        )
        self.assertEqual(recalled.policies, (verified,))
        self.assertEqual(
            {item.id for item in recalled.evidence}, {note.id, feedback.id}
        )

    def test_explicit_observation_reinforces_and_updates_a_version(self):
        first = evidence("user-a", "I prefer Premiere.", MAY_25)
        repeat = evidence("user-b", "Premiere is still my choice.", MAY_27)
        change = evidence("user-c", "I switched to DaVinci.", MAY_29)
        values = ("Premiere", "Premiere", "DaVinci")
        results = []
        for item, value in zip((first, repeat, change), values):
            observation = editor_observation(item, item.id, value, source="explicit")
            results.append(self.memory.observe(self.bank, observation, evidence=[item]))

        self.assertEqual(
            [result.status for result in results],
            ["confirmed", "reinforced", "revised"],
        )
        old_version, latest = self.store.fact_versions(self.bank)
        self.assertEqual(
            (old_version.value, old_version.valid_from, old_version.valid_to),
            ("Premiere", MAY_25, MAY_29),
        )
        self.assertEqual(set(old_version.evidence_ids), {first.id, repeat.id})
        self.assertEqual((latest.value, latest.valid_from), ("DaVinci", MAY_29))
        self.assertEqual(tuple(item.claim.value for item in self.store.observations(self.bank)), values)
        self.assertEqual(self.store.observations(str(uuid4())), ())

    def test_inferred_scoped_update_changes_policy_only_after_independent_support(self):
        preference = evidence("ordinary", "I prefer Premiere.")
        feedback = evidence(
            "feedback", "The Premiere tutorial was helpful.", MAY_25, "feedback"
        )
        ordinary = editor_observation(
            preference, "general", "Premiere", source="explicit"
        )
        self.memory.observe(self.bank, ordinary, evidence=[preference])
        policy = Policy(
            "premiere",
            "recommend",
            ("Rank Premiere guides first",),
            (preference.id,),
            requires_fact=FactRequirement("user", "editor", "Premiere"),
            validated_by=feedback.id,
        )
        self.memory.retain(self.bank, evidence=[feedback], policies=[policy])

        first = evidence(
            "work-edit", "Opened DaVinci for a work project.", MAY_27, "tool"
        )
        duplicate = evidence(
            "work-edit-summary", "Same work project used DaVinci.", MAY_27, "assistant"
        )
        second = evidence(
            "next-work-edit", "Used DaVinci on the next work project.", MAY_29, "tool"
        )
        scope = {"project": "work"}
        for item in (first, duplicate):
            observation = editor_observation(item, "project-a", "DaVinci", scope=scope)
            pending = self.memory.observe(self.bank, observation, evidence=[item])
            self.assertEqual((pending.status, pending.support), ("pending", 1))
        before = self.memory.recall(
            self.bank, "editor", as_of=MAY_29, context=scope, goal="recommend"
        )
        self.assertEqual([fact.value for fact in before.facts], ["Premiere"])
        self.assertEqual(before.policies, (policy,))

        independent = editor_observation(second, "project-b", "DaVinci", scope=scope)
        confirmed = self.memory.observe(self.bank, independent, evidence=[second])
        self.assertEqual((confirmed.status, confirmed.support), ("confirmed", 2))
        work = self.memory.recall(
            self.bank, "editor", as_of=MAY_29, context=scope, goal="recommend"
        )
        general = self.memory.recall(
            self.bank, "editor", as_of=MAY_29, goal="recommend"
        )
        self.assertEqual([fact.value for fact in work.facts], ["DaVinci"])
        self.assertFalse(work.policies)
        self.assertEqual([fact.value for fact in general.facts], ["Premiere"])
        self.assertEqual(general.policies, (policy,))

    def test_concurrent_independent_observations_promote_once(self):
        first = evidence("first", "The user edited one video in DaVinci.", MAY_27)
        second = evidence("second", "The user edited another video in DaVinci.", MAY_27)
        records = [first, second]
        observations = [
            editor_observation(item, item.id, "DaVinci", scope={"project": "work"})
            for item in records
        ]
        ready = Barrier(2, timeout=5)

        def submit(observation, item):
            ready.wait()
            return self.memory.observe(self.bank, observation, evidence=[item])

        with ThreadPoolExecutor(max_workers=2) as pool:
            decisions = list(pool.map(submit, observations, records))

        self.assertCountEqual(
            [decision.status for decision in decisions], ["pending", "confirmed"]
        )
        (version,) = self.store.fact_versions(self.bank)
        self.assertEqual((version.value, version.valid_from), ("DaVinci", MAY_27))
        self.assertCountEqual(version.evidence_ids, [first.id, second.id])
        self.assertEqual(
            [self.memory.observe(self.bank, event) for event in observations], decisions
        )
        self.assertEqual(self.store.fact_versions(self.bank), (version,))

    def test_hybrid_search_finds_evidence_without_lexical_overlap(self):
        def embed(text):
            first = text in {"My retriever enjoys fetch.", "dog exercise"}
            return [float(first), float(not first), *([0.0] * 382)]

        memory = DuetMem(self.store, embed=embed)
        match = evidence("fetch", "My retriever enjoys fetch.")
        distractor = evidence("other", "I bought a red car.", role="assistant")
        memory.retain(self.bank, evidence=[distractor, match])
        result = memory.recall(
            self.bank, "dog exercise", as_of=MAY_29, evidence_limit=1
        )
        self.assertEqual(result.evidence, (match,))

    def test_events_are_found_by_entity_and_period(self):
        records = []
        for event_id, summary, day, entities in (
            ("temple", "Walked through old temples.", 20, ("Kyoto",)),
            ("ramen", "Ate at a noodle counter.", 22, ("Kyoto", "Ichiran")),
            ("car", "Bought a red car.", 28, ("Toyota",)),
        ):
            source = evidence(event_id, summary, MAY_25.replace(day=day))
            event = Event(event_id, "user", summary, source.recorded_at, (source.id,), entities=entities)
            records.append((source, event))
        sources, events = zip(*records)
        self.memory.retain(self.bank, evidence=sources, events=events)
        self.memory.retain(self.bank, events=events[:1])

        def found(query, as_of=MAY_29, **options):
            result = self.memory.recall(self.bank, query, as_of=as_of, evidence_limit=0, **options)
            self.assertEqual(
                {item.id for item in result.evidence}, {event.id for event in result.events}
            )
            return [event.id for event in result.events]

        self.assertEqual(found("Where is Ichiran?"), ["ramen"])
        self.assertEqual(found("Where is Ichiran?", routes=frozenset({"keyword"})), [])
        # The direct match shares Kyoto with the noodle counter.
        self.assertEqual(found("temples"), ["temple", "ramen"])
        self.assertEqual(found("what happened", time_range=(MAY_27, MAY_29)), ["car"])
        self.assertEqual(found("red car", as_of=MAY_27), [])
        with self.assertRaises(ValueError):
            self.memory.retain(self.bank, events=[replace(events[0], summary="Rewritten.")])

    def test_inferred_value_in_two_situations_revises_the_default(self):
        stated = evidence("stated", "I prefer Premiere.")
        self.memory.observe(
            self.bank, editor_observation(stated, "stated", "Premiere", source="explicit"),
            evidence=[stated],
        )
        decisions = []
        for name, project, day in (("work", "work", 27), ("hobby", "hobby", 29), ("school", "school", 30)):
            source = evidence(name, f"Edited the {project} video in DaVinci.", MAY_25.replace(day=day), "tool")
            observation = editor_observation(source, name, "DaVinci", scope={"project": project})
            decisions.append(self.memory.observe(self.bank, observation, evidence=[source]))

        self.assertEqual(
            [(item.status, item.support, item.scope) for item in decisions],
            [("pending", 1, {"project": "work"}), ("revised", 2, {}), ("reinforced", 1, {})],
        )
        result = self.memory.recall(
            self.bank, "Compare editor choices", as_of=MAY_29.replace(day=30), context={"project": "work"},
            evidence_limit=0,
        )
        self.assertEqual([fact.value for fact in result.facts], ["DaVinci"])
        self.assertEqual([fact.value for fact in result.history], ["Premiere"])
        self.assertEqual(
            {item.id for item in result.evidence}, {"work", "hobby", "school", "stated"}
        )
        self.assertFalse(self.store.pending_claims(self.bank))

    def test_uses_activate_suspend_and_revalidate_a_policy(self):
        note = evidence("note", "The published setup uses the local CLI.", role="assistant")
        policy = Policy(
            "setup", "configure", ("Use the local CLI",), (note.id,), kind="skill",
            recovery=("Reinstall the CLI",),
        )
        self.memory.retain(self.bank, evidence=[note], policies=[policy])
        reports = [
            evidence(f"run-{day}", "Result of the setup steps.", MAY_25.replace(day=day), "tool")
            for day in (26, 27, 28)
        ]
        worked, failed, failed_again = (
            Outcome(report.id, policy.id, success, report.id, environment={"cli": "1"})
            for report, success in zip(reports, (True, False, False))
        )

        def recall(as_of=MAY_29, **options):
            result = self.memory.recall(
                self.bank, "setup", as_of=as_of, goal="configure", evidence_limit=0, **options
            )
            return result.policies, result.candidates

        self.assertEqual(recall(), ((), (policy,)))
        with self.assertRaises(ValueError):
            self.memory.record_outcome(self.bank, Outcome("claimed", policy.id, True, note.id))
        with self.assertRaises(ValueError):
            self.memory.record_outcome(
                self.bank, replace(worked, policy_id="missing"), evidence=reports[:1]
            )
        self.assertFalse(self.store.get_evidence(self.bank, [reports[0].id]))

        self.memory.record_outcome(self.bank, worked, evidence=reports[:1])
        self.memory.record_outcome(self.bank, worked)
        with self.assertRaises(ValueError):
            self.memory.record_outcome(self.bank, replace(worked, success=False))
        self.assertEqual(recall(), ((policy,), ()))
        self.assertEqual(recall(environment={"cli": "2"}), ((), (policy,)))
        self.assertEqual(recall(as_of=MAY_25), ((), (policy,)))

        self.memory.record_outcome(self.bank, failed, evidence=reports[1:2])
        self.assertEqual(recall(), ((policy,), ()))
        self.memory.record_outcome(self.bank, failed_again, evidence=reports[2:])
        self.assertEqual(recall(), ((), ()))
        self.assertEqual(recall(failure_limit=3), ((policy,), ()))

    def test_ingest_stores_a_segment_once_and_counts_a_retelling_once(self):
        claim = {
            "subject": "user", "attribute": "editor", "value": "DaVinci Resolve",
            "kind": "preference", "source": "inferred", "scope": {"project": "work"},
            "turns": [1],
        }
        replies = {
            "work-1": {
                "events": [{
                    "ref": "e1", "kind": "task", "subject": "user",
                    "summary": "Exported the client video in DaVinci Resolve.",
                    "outcome": "The export presets worked.",
                    "actions": ["Offered DaVinci export presets"],
                    "context": {"project": "work"}, "entities": ["DaVinci Resolve"],
                    "turns": [1, 2, 3],
                }],
                "claims": [{**claim, "event": "e1"}, {"subject": "user", "turns": [1]}],
                "procedures": [{
                    "event": "e1", "policy": None, "kind": "skill", "goal": "export video",
                    "steps": ["Offer DaVinci export presets"], "result": "success",
                    "turns": [2, 3],
                }],
            },
            "recap": {
                "events": [{"ref": "work-1:1-3/e1", "turns": [1]}],
                "claims": [{**claim, "event": "work-1:1-3/e1"}],
                "procedures": [],
            },
            "work-2": {
                "events": [{
                    "ref": "e1", "subject": "user", "summary": "Cut another client video.",
                    "context": {"project": "work"}, "entities": ["DaVinci Resolve"], "turns": [1],
                }],
                "claims": [{**claim, "event": "e1"}],
                "procedures": [
                    {"event": "e1", "policy": "work-1:1-3/p1", "result": "failure", "turns": [1]}
                ],
            },
        }
        corrections = {
            "events": [
                {"ref": "e9", "subject": "user", "summary": "Exported a video.", "turns": [1]}
            ],
            "claims": [
                {"subject": "user", "attribute": "export preset", "value": "H.264",
                 "kind": "preference", "source": "explicit", "turns": [3]},
                {**claim, "event": "work-1:1-3/e1"},
            ],
            "procedures": [
                {"policy": None, "goal": "export video", "steps": ["Repeat"], "turns": [2]}
            ],
        }
        prompts = []

        def complete(prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                return "The segment mentions a video."
            if "(kind | record | reason)" in prompt:
                return json.dumps(corrections)
            session = next(name for name in replies if f"session {name}," in prompt)
            return json.dumps(replies[session])

        def session(name, day, *texts):
            roles = ("user", "assistant", "user")
            return [
                Evidence(f"{name}-{number}", name, str(number), role, text, MAY_25.replace(day=day))
                for number, (role, text) in enumerate(zip(roles, texts), 1)
            ]

        memory = DuetMem(self.store, complete=complete)
        first_session = session(
            "work-1", 25, "I exported the client video in DaVinci Resolve today.",
            "Noted. Here are export presets for DaVinci.", "Thanks, those presets worked.",
        )
        first = memory.ingest(self.bank, first_session)
        self.assertEqual((first.segments, len(prompts)), (1, 2))
        self.assertEqual([(item.status, item.support) for item in first.decisions], [("pending", 1)])
        self.assertEqual(
            [(item.segment, item.kind, item.record) for item in first.refused],
            [("work-1:1-3", "claim", {"subject": "user", "turns": [1]})],
        )
        self.assertEqual(self.store.refusals(self.bank), first.refused)
        self.assertEqual(memory.ingest(self.bank, first_session).segments, 0)
        self.assertEqual(len(prompts), 2)

        # A repair pass sees what the segment already stored and the refused
        # record, and may add one claim. The repeated event, claim and procedure
        # in its reply are left out.
        fixed = memory.ingest(self.bank, first_session, retry_refused=True)
        self.assertIn("| attribute must be non-empty text", prompts[-1])
        self.assertIn("- work-1:1-3/e1 | 2023-05-25 | Exported the client video", prompts[-1])
        self.assertIn("- work-1:1-3/p1 | skill | export video", prompts[-1])
        self.assertEqual((fixed.segments, fixed.refused), (1, ()))
        self.assertEqual([(item.status, item.support) for item in fixed.decisions], [("confirmed", 1)])
        self.assertEqual(self.store.refusals(self.bank), ())
        self.assertEqual(
            [fact.attribute for fact in self.store.fact_versions(self.bank)], ["export preset"]
        )
        self.assertEqual([policy.id for policy in self.store.policies(self.bank)], ["work-1:1-3/p1"])
        self.assertEqual(self.store.segment_events(self.bank, "work-1:1-3")[0].id, "work-1:1-3/e1")
        self.assertEqual(memory.ingest(self.bank, first_session, retry_refused=True).segments, 0)
        self.assertEqual(len(prompts), 3)

        recap = memory.ingest(
            self.bank, session("recap", 27, "As I said, I exported that client video in DaVinci Resolve.")
        )
        self.assertIn("- work-1:1-3/e1 | 2023-05-25 | Exported the client video", prompts[-1])
        self.assertIn('- user | editor | preference | {"project": "work"} | DaVinci Resolve', prompts[-1])
        self.assertEqual([(item.status, item.support) for item in recap.decisions], [("pending", 1)])

        later = memory.ingest(
            self.bank, session("work-2", 29, "I cut another client video in DaVinci Resolve.")
        )
        self.assertIn("- work-1:1-3/p1 | skill | export video", prompts[-1])
        self.assertEqual([(item.status, item.support) for item in later.decisions], [("confirmed", 2)])
        self.assertFalse(recap.refused or later.refused)

        result = memory.recall(
            self.bank, "Which editor for the client video?", as_of=MAY_29,
            context={"project": "work"}, goal="export video",
        )
        self.assertEqual(
            {fact.attribute: fact.value for fact in result.facts},
            {"editor": "DaVinci Resolve", "export preset": "H.264"},
        )
        self.assertEqual([event.id for event in result.events], ["work-2:1-1/e1", "work-1:1-3/e1"])
        self.assertEqual(
            result.events[1].evidence_ids, ("work-1-1", "work-1-2", "work-1-3", "recap-1")
        )
        self.assertEqual([policy.id for policy in result.policies], ["work-1:1-3/p1"])
        self.assertFalse(
            memory.recall(
                self.bank, "editor", as_of=MAY_29, goal="export video", failure_limit=1
            ).policies
        )

    def test_late_arrival_is_placed_without_undoing_later_observations(self):
        def source(name, value, day, role="user"):
            return evidence(name, f"Edited in {value}.", MAY_25.replace(day=day), role)

        def state(bank, name, value, day):
            item = source(name, value, day)
            observation = editor_observation(item, name, value, source="explicit")
            return observation, self.memory.observe(bank, observation, evidence=[item])

        def versions(bank):
            return [(fact.value, fact.valid_from.day) for fact in self.store.fact_versions(bank)]

        for late in ("observe", "retain"):
            with self.subTest(late=late):
                bank = str(uuid4())
                state(bank, "first", "Premiere", 21)
                again, decision = state(bank, "again", "Premiere", 25)
                self.assertEqual(decision.status, "reinforced")
                if late == "observe":
                    self.assertEqual(state(bank, "between", "DaVinci", 23)[1].status, "revised")
                else:
                    item = source("between", "DaVinci", 23)
                    fact = editor_observation(item, "between", "DaVinci").claim
                    self.memory.retain(bank, evidence=[item], facts=[fact])
                self.assertEqual(versions(bank), [("Premiere", 21), ("DaVinci", 23), ("Premiere", 25)])
                now = self.memory.recall(
                    bank, "editor", as_of=MAY_29, subject="user", attribute="editor"
                )
                self.assertEqual([fact.value for fact in now.facts], ["Premiere"])
                replayed = self.memory.observe(bank, again)
                self.assertEqual((replayed.status, replayed.valid_from.day), ("revised", 25))

        # A pending inference is promoted when an earlier independent one arrives.
        bank = str(uuid4())
        for name, day, expected in (("later", 28, ("pending", 1)), ("earlier", 26, ("pending", 1))):
            item = source(name, "iMovie", day, "tool")
            decision = self.memory.observe(
                bank, editor_observation(item, name, "iMovie"), evidence=[item]
            )
            self.assertEqual((decision.status, decision.support), expected)
        self.assertEqual(versions(bank), [("iMovie", 28)])
        (version,) = self.store.fact_versions(bank)
        self.assertCountEqual(version.evidence_ids, ["later", "earlier"])

    def test_retold_experience_and_earlier_values_keep_their_place_in_time(self):
        def stated(attribute, value, **fields):
            kind = "preference" if attribute == "editor" else "state"
            return {
                "subject": "user", "attribute": attribute, "value": value, "kind": kind,
                "source": "explicit", "turns": [1], **fields,
            }

        replies = {
            "old": {
                "events": [{"ref": "e1", "subject": "user",
                            "summary": "Edited the wedding video in Premiere.", "turns": [1]}],
                "claims": [stated("editor", "Premiere", event="e1")],
                "procedures": [],
            },
            "switch": {"events": [], "claims": [stated("editor", "DaVinci")], "procedures": []},
            "retell": {
                "events": [{"ref": "old:1-1/e1", "turns": [1]}],
                "claims": [
                    stated("editor", "Premiere", event="old:1-1/e1"),
                    stated("5K best", "27:12", valid_from="2022-05-20"),
                    stated("5K best", "25:50"),
                ],
                "procedures": [],
            },
        }

        def complete(prompt):
            return json.dumps(next(
                reply for name, reply in replies.items() if f"session {name}," in prompt
            ))

        memory = DuetMem(self.store, complete=complete)
        statuses = []
        for name, day, said in (
            ("old", 21, "I edited the wedding video in Premiere."),
            ("switch", 25, "I have switched to DaVinci."),
            ("retell", 28, "Back when I cut the wedding video in Premiere, my 5K took 27:12."
                           " Now it is 25:50."),
        ):
            turn = Evidence(f"{name}-1", name, "1", "user", said, MAY_25.replace(day=day))
            report = memory.ingest(self.bank, [turn])
            self.assertFalse(report.refused)
            statuses.append([decision.status for decision in report.decisions])
        self.assertEqual(
            statuses, [["confirmed"], ["revised"], ["reinforced", "confirmed", "revised"]]
        )

        result = memory.recall(self.bank, "Compare editor and 5K times", as_of=MAY_29, evidence_limit=0)
        self.assertEqual(
            {fact.attribute: fact.value for fact in result.facts},
            {"editor": "DaVinci", "5K best": "25:50"},
        )
        self.assertEqual(
            {fact.attribute: fact.value for fact in result.history},
            {"editor": "Premiere", "5K best": "27:12"},
        )
        wedding = self.store.segment_events(self.bank, "old:1-1")[0]
        self.assertEqual(wedding.evidence_ids, ("old-1", "retell-1"))
