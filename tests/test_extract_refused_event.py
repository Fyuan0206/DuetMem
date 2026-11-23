import json
import unittest
from datetime import UTC, datetime

from duetmem.memory.extract import parse_extraction
from duetmem.memory.models import Evidence


AT = datetime(2023, 10, 24, 8, 45, tzinfo=UTC)


class RefusedEventClaimTests(unittest.TestCase):
    def setUp(self):
        self.turns = (
            Evidence("recap", "chat", "0", "assistant", "You lead a team of five engineers as manager.", AT),
            Evidence("answer", "chat", "1", "user", "I now lead a team of five engineers.", AT),
        )
        self.event = {"ref": "e2", "subject": "user", "summary": "Discussed team size.", "turns": []}
        self.claim = {
            "event": "e2", "subject": "user", "attribute": "team leadership role",
            "value": "Lead a team of five engineers", "source": "explicit",
            "kind": "state", "scope": {"project": "work"},
            "valid_from": "2023-10-24", "turns": [2],
        }

    def parse(self, events, claim, *, procedures=()):
        return parse_extraction(json.dumps({
            "events": events, "claims": [claim], "procedures": list(procedures),
        }), self.turns)

    def test_independently_cited_and_dated_explicit_claim_survives_invalid_event_citations(self):
        for citations in ([], [3]):
            with self.subTest(citations=citations):
                result = self.parse([{**self.event, "turns": citations}], self.claim)
                self.assertFalse(result.events)
                self.assertEqual([item.kind for item in result.refused], ["event"])
                observation, = result.observations
                self.assertEqual(observation.event_id, observation.id)
                self.assertEqual(observation.source, "explicit")
                self.assertEqual(observation.claim.evidence_ids, ("answer",))
                self.assertEqual(observation.claim.valid_from, AT.replace(hour=0, minute=0))
                self.assertEqual(observation.claim.scope, {"project": "work"})
                self.assertEqual(observation.claim.value, self.claim["value"])

    def test_unknown_event_or_claim_without_independent_support_still_gets_refused(self):
        for changes in (
            {"event": "e9"}, {"event": []}, {"source": "inferred"},
            {"turns": [1]}, {"turns": [3]}, {"valid_from": None},
            {"valid_from": "tomorrow"}, {"valid_from": "2023-10-25"},
            {"value": "lead a team of fiv"}, {"value": "manager", "turns": [1, 2]},
        ):
            with self.subTest(changes=changes):
                result = self.parse([self.event], {**self.claim, **changes})
                self.assertFalse(result.observations)
                self.assertEqual([item.kind for item in result.refused], ["event", "claim"])

    def test_event_refusal_unrelated_to_citations_does_not_trigger_salvage(self):
        result = self.parse([{**self.event, "subject": None, "turns": [2]}], self.claim)
        self.assertFalse(result.observations)
        self.assertEqual([item.kind for item in result.refused], ["event", "claim"])

    def test_valid_event_binding_wins_and_procedures_require_valid_events(self):
        result = self.parse([self.event, {**self.event, "turns": [2]}], self.claim)
        self.assertEqual(result.observations[0].event_id, result.events[0].id)

        result = self.parse([self.event], self.claim, procedures=(
            {"event": "e2", "goal": "delegate", "steps": ["Assign tasks"], "turns": [2]},
        ))
        self.assertFalse(result.policies)
        self.assertEqual([item.kind for item in result.refused], ["event", "procedure"])
