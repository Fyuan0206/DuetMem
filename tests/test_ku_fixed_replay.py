from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import duetmem
from evals.knowledge_update import runner
from evals.knowledge_update.protocol import parse_time
from tools.cohort import predict
from tools.ku_fixed_replay import frozen_recall, validate_replay


class FixedFirstRoundTests(unittest.TestCase):
    def setUp(self):
        common = dict(question_id="q", question_type="knowledge-update", question="What is my current job?")
        self.item = dict(
            common, answer="Tutor", question_date="2024/03/20 (Wed) 09:00",
            haystack_dates=["2024/03/18 (Mon) 12:30"], haystack_session_ids=["s"],
            haystack_sessions=[[{"role": "user", "content": "I was a clerk."},
                                {"role": "user", "content": "I am now a tutor."}]],
        )
        context = "Selected version: Tutor\n- [q:s:1] I am now a tutor.\n- [q:s:0] I was a clerk."
        self.archive = dict(
            common, reference="Tutor", memory_context=context, memory_sha256=sha256(context.encode()).hexdigest(),
            evidence_groups=[], retrieved_count=2, cited_evidence_ids=["q:s:1"],
            recall_trace={"asked_at": "2024-03-20T23:59:59.999999+00:00", "included_evidence_ids": ["q:s:1", "q:s:0"],
                          "included_raw_ids": ["q:s:0"], "unsupported": ["missing date"], "dropped": 3},
        )

    def test_predict_preserves_full_context_without_a_store(self):
        fixed = frozen_recall(self.item, self.archive)
        recalled, trace, context = fixed
        self.assertEqual([turn.id for turn in recalled.evidence], ["q:s:1", "q:s:0"])
        self.assertEqual([turn.id for turn in recalled.raw_evidence], ["q:s:0"])
        self.assertEqual((recalled.unsupported, recalled.dropped), (("missing date",), 3))
        self.assertEqual(context, self.archive["memory_context"])
        self.assertIsNot(trace, self.archive["recall_trace"])
        original = SimpleNamespace(timestamp=parse_time, ground_prediction=Mock(return_value={
            "prediction": "Tutor", "abstain": False, "cited_evidence_ids": ["q:s:1"],
        }))
        protocol = SimpleNamespace(count_prompt=lambda _: 1, MAX_TOKENS=10, CONTEXT_LIMIT=100)
        row = predict(self.item, "bank", None, None, SimpleNamespace(), protocol, duetmem, original,
                      runner, None, episodic_mode="off", fixed_recall=fixed)
        validate_replay(row, self.archive)
        self.assertEqual(row["memory_context"], context)
        row["recall_trace"]["included_evidence_ids"].reverse()
        with self.assertRaises(ValueError):
            validate_replay(row, self.archive)

    def test_invalid_archive_fails_before_answering(self):
        altered = deepcopy(self.archive)
        altered["recall_trace"]["included_raw_ids"] = ["outside"]
        missing = "No original turns"
        for row in (
            altered,
            dict(self.archive, memory_context=missing),
            dict(self.archive, memory_context=missing, memory_sha256=sha256(missing.encode()).hexdigest()),
            dict(self.archive, evidence_groups=[{"source_ids": ["q:s:0"]}]),
            dict(self.archive, episodic_reflection={"supplemental_evidence_ids": ["extra"]}),
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                frozen_recall(self.item, row)

    def test_rejects_changed_context_count_or_citation_before_grading(self):
        changed = self.archive["memory_context"] + "\nmore"
        for patch in (
            {"memory_context": changed, "memory_sha256": sha256(changed.encode()).hexdigest()},
            {"question_id": "other"}, {"cited_evidence_ids": ["outside"]}, {"retrieved_count": 1},
            {"episodic_reflection": {"supplemental_evidence_ids": ["extra"]}},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                validate_replay(dict(self.archive, **patch), self.archive)
