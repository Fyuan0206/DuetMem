import unittest
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta
from unittest.mock import Mock

from duetmem import DuetMem, Evidence
from duetmem.memory.query import plan_query


ASKED_AT = datetime(2023, 4, 10, 23, 59, tzinfo=UTC)


class TemporalReferenceRetrievalTests(unittest.TestCase):
    def test_first_issue_after_named_event_keeps_both_source_turns(self):
        question = "What was the first issue I noticed with my scooter after its first service?"
        issue = Evidence("issue", "problems", "2", "user", "My scooter's GPS stopped working on March 22.", ASKED_AT)
        service = Evidence("service", "maintenance", "0", "user", "I serviced the scooter for the first time on March 15.", ASKED_AT)
        distraction = Evidence("other", "maintenance", "1", "assistant", "Here are some scooter maintenance tips.", ASKED_AT)
        hits = {
            "issue I noticed with my scooter": (issue,),
            "its first service": (service,),
            question: (service, distraction),
        }
        store = Mock()
        store.read_snapshot.return_value = nullcontext(store)
        store.search_events.return_value = ()
        store.search_evidence.side_effect = lambda bank, query, vector, limit, **kwargs: hits[query][:limit]
        store.fact_versions.return_value = ()
        store.get_evidence.return_value = ()

        trace = {}
        recalled = DuetMem(store).recall("bank", question, asked_at=ASKED_AT, evidence_limit=3, trace=trace)

        self.assertEqual(recalled.raw_evidence, (issue, service, distraction))
        self.assertEqual([row["route"] for row in trace["retrieval"]], ["anchor", "anchor", "query"])

    def test_optional_two_anchor_coverage_survives_global_reranker_bias(self):
        question = "Which device did I get first, the Northstar Comet X3 or the Ridgebook Air 14?"
        phone = Evidence("phone", "upgrade", "0", "user", "I got the Northstar Comet X3 in February.", ASKED_AT)
        phone_case = Evidence("case", "upgrade", "1", "user", "My Northstar Comet X3 needs a case.", ASKED_AT)
        laptop = Evidence("laptop", "delivery", "0", "user", "The Ridgebook Air 14 arrived in March.", ASKED_AT)
        hits = {
            "the Northstar Comet X3": (phone, phone_case),
            "the Ridgebook Air 14": (phone, phone_case, laptop),
            question: (phone, phone_case, laptop),
        }
        store = Mock()
        store.read_snapshot.return_value = nullcontext(store)
        store.search_events.return_value = ()
        store.search_evidence.side_effect = lambda bank, terms, vector, limit, **kwargs: hits[terms][:limit]
        store.fact_versions.return_value = ()
        store.get_evidence.return_value = ()
        scores = {phone.text: 3, phone_case.text: 2, laptop.text: 1}
        memory = DuetMem(store, rerank=lambda query, texts: [scores[text] for text in texts])

        original = memory.recall("bank", question, asked_at=ASKED_AT, evidence_limit=2)
        self.assertEqual(original.raw_evidence, (phone, phone_case))

        trace = {}
        recalled = memory.recall(
            "bank", question, asked_at=ASKED_AT, evidence_limit=2, cover_anchors=True, trace=trace,
        )
        self.assertEqual(recalled.raw_evidence, (phone, laptop))
        lane = trace["anchors"][1]
        self.assertEqual(lane["before_rerank_ids"], ("phone", "case", "laptop"))
        self.assertEqual(lane["after_rerank_ids"], ("phone", "case", "laptop"))
        self.assertEqual(lane["candidate_ids"], ("laptop", "phone"))
        self.assertEqual(lane["included_ids"], ("laptop", "phone"))

    def test_structured_date_lookup_keeps_later_report_within_visibility(self):
        question = "Which book did I finish yesterday?"
        older = ASKED_AT - timedelta(days=1)
        later_report = Evidence(
            "later", "reading", "0", "user", "Yesterday I finished The Nightingale.", ASKED_AT, older,
        )
        unseen = Evidence(
            "future", "reading", "1", "user", "The book I finished was The Nightingale.",
            ASKED_AT + timedelta(minutes=1), older,
        )
        store = Mock()
        store.read_snapshot.return_value = nullcontext(store)
        store.search_events.return_value = ()
        store.fact_versions.return_value = ()
        store.get_evidence.return_value = ()

        def search(bank, terms, vector, limit, *, as_of, time_range=None):
            return tuple(
                turn for turn in (later_report, unseen)
                if turn.recorded_at <= as_of and (
                    time_range is None or time_range[0] <= turn.occurred_at <= time_range[1]
                )
            )[:limit]

        store.search_evidence.side_effect = search
        trace = {}
        recalled = DuetMem(store).recall("bank", question, asked_at=ASKED_AT, cover_anchors=True, trace=trace)

        self.assertEqual(trace["intent"], "time_lookup")
        self.assertEqual(trace["asked_at"], ASKED_AT)
        self.assertEqual(trace["target_at"].date(), older.date())
        self.assertEqual(recalled.raw_evidence, (later_report,))
        self.assertEqual([row["route"] for row in trace["retrieval"]], ["time", "query"])

    def test_ordinal_before_named_event_uses_only_question_spans(self):
        plan = plan_query("Which was the last workshop before my certification exam?", asked_at=ASKED_AT)
        self.assertEqual(plan.intent, "temporal_order")
        self.assertEqual(plan.subqueries, ("workshop", "my certification exam"))
        self.assertIsNone(plan.target_at)
        self.assertIsNone(plan.time_range)

    def test_ambiguous_and_undated_references_do_not_become_anchors(self):
        for question in (
            "What was the first issue I had after the inspection or the software update?",
            "What was the first issue I had after the inspection after the move?",
            "Which was the last workshop before 2023-04-03?",
        ):
            with self.subTest(question=question):
                self.assertEqual(plan_query(question, asked_at=ASKED_AT).subqueries, ())
