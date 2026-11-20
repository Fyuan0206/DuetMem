import io
import json
import unittest
from datetime import UTC, datetime
from unittest.mock import patch

from duetmem.memory.extract import extraction_prompt, parse_extraction
from duetmem.memory.models import Event, Evidence, Policy, Refusal
from duetmem.providers import chat


AT = datetime(2023, 5, 27, tzinfo=UTC)


class ExtractionContractTests(unittest.TestCase):
    def setUp(self):
        self.turns = (
            Evidence("source-1", "chat", "17", "user", "I use DaVinci for work.", AT),
            Evidence("source-2", "chat", "18", "assistant", "Here are export settings.", AT),
            Evidence("source-3", "chat", "19", "user", "Those settings worked.", AT),
        )

    def reply(self, *, events=(), claims=(), procedures=()):
        return json.dumps({
            "events": list(events), "claims": list(claims), "procedures": list(procedures),
        })

    def claim(self, **changes):
        return {
            "subject": "user", "attribute": "editor", "value": "DaVinci",
            "kind": "preference", "source": "explicit", "turns": [1], **changes,
        }

    def event(self, **changes):
        return {"ref": "e1", "subject": "user", "summary": "Edited a video.", "turns": [1], **changes}

    def test_three_explicit_empty_arrays_are_a_success(self):
        for enabled in (True, False):
            found = parse_extraction(self.reply(), self.turns, include_procedures=enabled)
            self.assertFalse(found.events or found.observations or found.policies or found.refused)

    def test_missing_null_or_wrong_top_level_arrays_fail_for_retry(self):
        base = {"events": [], "claims": [], "procedures": []}
        for key in base:
            for replacement in (None, {}, "", 0, False):
                with self.subTest(key=key, replacement=replacement):
                    with self.assertRaisesRegex(ValueError, f"{key} must be present as an array"):
                        parse_extraction(json.dumps({**base, key: replacement}), self.turns)
            with self.subTest(missing=key):
                with self.assertRaisesRegex(ValueError, f"{key} must be present as an array"):
                    parse_extraction(json.dumps({k: v for k, v in base.items() if k != key}), self.turns)
        with self.assertRaises(ValueError):
            parse_extraction("{}", self.turns)

    def test_fenced_json_and_thinking_remain_accepted(self):
        reply = "<think>{not json}</think>\n```json\n" + self.reply(claims=[self.claim()]) + "\n```"
        found = parse_extraction(reply, self.turns)
        self.assertEqual(len(found.observations), 1)
        self.assertFalse(found.refused)

    def test_bad_record_does_not_discard_its_valid_sibling(self):
        found = parse_extraction(
            self.reply(claims=[self.claim(turns=[99]), self.claim()]), self.turns,
        )
        self.assertEqual(len(found.observations), 1)
        self.assertEqual(len(found.refused), 1)
        self.assertEqual(found.refused[0].record["turns"], [99])
        self.assertEqual(found.observations[0].claim.evidence_ids, ("source-1",))

    def test_knowledge_only_rejects_nonempty_procedures_before_repair_limits(self):
        refusal = Refusal("chat:17-19", "claim", self.claim(turns=[99]), "unknown turn")
        for repairing in ((), (refusal,)):
            with self.subTest(repairing=bool(repairing)):
                with self.assertRaisesRegex(ValueError, "procedures must be empty"):
                    parse_extraction(
                        self.reply(claims=[self.claim()], procedures=[{}]), self.turns,
                        repairing=repairing, include_procedures=False,
                    )

    def test_knowledge_only_prompt_omits_policy_context_and_schema(self):
        policy = Policy("old-policy", "private-policy-goal", ("private-policy-step",), ("source-1",))
        prompt = extraction_prompt(self.turns, policies=[policy], include_procedures=False)
        self.assertIn('"procedures": []', prompt)
        self.assertIn("Always include all three arrays", prompt)
        self.assertNotIn("private-policy", prompt)
        self.assertNotIn("Known procedures", prompt)
        self.assertNotIn('"steps"', prompt)
        self.assertIn("private-policy-step", extraction_prompt(self.turns, policies=[policy]))

    def test_knowledge_only_preserves_disabled_procedure_refusals(self):
        old_procedure = Refusal("chat:17-19", "procedure", {"goal": "old-private-goal"}, "no steps")
        old_claim = Refusal("chat:17-19", "claim", self.claim(turns=[99]), "unknown turn")
        prompt = extraction_prompt(
            self.turns, refused=[old_procedure, old_claim], include_procedures=False,
        )
        self.assertNotIn("old-private-goal", prompt)
        found = parse_extraction(
            self.reply(claims=[self.claim(), self.claim(value="Another value")]),
            self.turns, number=2, repairing=[old_procedure, old_claim], include_procedures=False,
        )
        self.assertEqual(len(found.observations), 1)
        self.assertEqual(found.refused, (old_procedure,))
        self.assertIn("~2/c1", found.observations[0].id)

    def test_citations_use_local_integer_positions_and_deduplicate(self):
        found = parse_extraction(self.reply(claims=[self.claim(turns=[1, 1, 3, 1])]), self.turns)
        self.assertEqual(found.observations[0].claim.evidence_ids, ("source-1", "source-3"))
        for bad in (0, 17, "1", "source-1", True, 1.0):
            with self.subTest(turn=bad):
                refused = parse_extraction(self.reply(claims=[self.claim(turns=[bad])]), self.turns)
                self.assertFalse(refused.observations)
                self.assertEqual(len(refused.refused), 1)

    def test_duplicate_new_event_ref_cannot_rebind_claim(self):
        found = parse_extraction(self.reply(
            events=[self.event(), self.event(summary="A different event.", turns=[3])],
            claims=[self.claim(event="e1")],
        ), self.turns)
        self.assertEqual(len(found.events), 1)
        self.assertEqual(found.observations[0].event_id, found.events[0].id)
        self.assertEqual(found.events[0].summary, "Edited a video.")
        self.assertIn("duplicate event reference", found.refused[0].reason)

    def test_known_event_can_be_cited_directly_or_retold_again(self):
        known = Event("known/e1", "user", "An earlier editing project.", AT.replace(day=25), ("old",))
        found = parse_extraction(self.reply(
            events=[{"ref": known.id, "turns": [1]}, {"ref": known.id, "turns": [3]}],
            claims=[self.claim(event=known.id)],
        ), self.turns, [known])
        self.assertFalse(found.events or found.refused)
        self.assertEqual(found.retold[known.id], ("source-1", "source-3"))
        direct = parse_extraction(self.reply(claims=[self.claim(event=known.id)]), self.turns, [known])
        self.assertEqual(direct.observations[0].event_id, known.id)
        self.assertEqual(direct.observations[0].claim.valid_from, known.recorded_at)

    def test_references_must_be_nonempty_text(self):
        for invalid in (1, [], {}, "", "bad\0ref"):
            with self.subTest(ref=invalid):
                found = parse_extraction(self.reply(events=[self.event(ref=invalid)]), self.turns)
                self.assertFalse(found.events)
                self.assertEqual(len(found.refused), 1)
                claim = parse_extraction(self.reply(claims=[self.claim(event=invalid)]), self.turns)
                self.assertFalse(claim.observations)
                self.assertEqual(len(claim.refused), 1)

    def test_default_still_learns_a_confirmed_procedure(self):
        found = parse_extraction(self.reply(procedures=[{
            "goal": "export", "steps": ["Apply the export settings"],
            "turns": [2, 3], "result": "success",
        }]), self.turns)
        self.assertEqual(len(found.policies), 1)
        self.assertEqual(found.outcomes[0].evidence_id, "source-3")
        self.assertFalse(found.refused)


class ChatResponseTests(unittest.TestCase):
    def complete(self, reply):
        response = io.BytesIO(json.dumps(reply).encode("utf-8"))
        with patch("duetmem.providers.urlopen", return_value=response):
            return chat("http://unused.invalid/v1", "requested-alias")("prompt")

    def test_completed_text_keeps_string_interface_and_endpoint_aliases(self):
        self.assertEqual(self.complete({
            "model": "provider-model-name", "usage": {"total_tokens": 20},
            "choices": [{"message": {"content": "  valid text  "}, "finish_reason": "stop"}],
        }), "  valid text  ")
        self.assertEqual(self.complete({"choices": [{"message": {"content": "text"}}]}), "text")

    def test_explicitly_unfinished_or_filtered_output_fails(self):
        for reason in ("length", "content_filter", "tool_calls"):
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ValueError, "did not complete normally"):
                    self.complete({"choices": [{"message": {"content": "partial"}, "finish_reason": reason}]})

    def test_missing_empty_or_nontext_content_fails(self):
        for reply in ({}, {"choices": []}, {"choices": [None]}, {"choices": [{}]}):
            with self.subTest(reply=reply):
                with self.assertRaisesRegex(ValueError, "no usable text choice"):
                    self.complete(reply)
        for content in (None, "", "  ", [], {}, 1):
            with self.subTest(content=content):
                with self.assertRaisesRegex(ValueError, "non-empty text"):
                    self.complete({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})


if __name__ == "__main__":
    unittest.main()
