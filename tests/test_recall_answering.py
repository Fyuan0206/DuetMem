import unittest

from duetmem.memory.answering import (
    ENTITY_RECALL, ORDINARY_RECALL, RECALL_PROMPTS, REVISION_RECALL, recall_prompt, recall_style,
)


class RecallPromptTest(unittest.TestCase):
    def test_state_cue_takes_precedence_over_attribute_phrase(self):
        question = "Where does my sister live now?"

        self.assertEqual(recall_style(question), "revision")

    def test_attribute_lookup_uses_entity_prompt(self):
        question = "Where did I redeem a $3 voucher for art supplies?"

        self.assertEqual(recall_style(question), "entity")

    def test_ordered_recall_uses_ordinary_prompt(self):
        question = "Can you remind me of the shift rotation for Sunday?"

        self.assertEqual(recall_style(question), "ordinary")

    def test_implicit_record_and_ordered_state_comparison(self):
        self.assertEqual(recall_style("What was my personal best time in the run?"), "revision")
        style, prompt = recall_prompt("Do I go to the gym more often than I did before?", intent="compare")
        self.assertEqual(style, "comparison")
        self.assertIn("which is earlier and which is later", prompt)

    def test_every_prompt_keeps_the_grounded_output_contract(self):
        for prompt in RECALL_PROMPTS.values():
            self.assertIn("Return only JSON with answer", prompt)
            self.assertIn("evidence_ids", prompt)
            self.assertIn("abstain", prompt)

    def test_prompts_are_distinct_and_keep_their_answer_requirements(self):
        self.assertEqual(len({ORDINARY_RECALL, ENTITY_RECALL, REVISION_RECALL}), 3)
        self.assertIn("do not shorten a complete list", ORDINARY_RECALL)
        self.assertIn("complete requested detail", ENTITY_RECALL)
        self.assertIn("latest applicable first-hand statement", REVISION_RECALL)

    def test_question_must_be_text(self):
        with self.assertRaises(ValueError):
            recall_prompt("bad\0question")
        with self.assertRaises(ValueError):
            recall_prompt(None)


if __name__ == "__main__":
    unittest.main()
