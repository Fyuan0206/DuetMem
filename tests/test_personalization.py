from datetime import UTC, datetime
import unittest

from duetmem.memory.models import Event, Evidence, FactVersion
from duetmem.memory.select import personalization_events, personalization_source_ids, select_knowledge


WHEN = datetime(2024, 3, 20, tzinfo=UTC)
QUERY = "Can you suggest some accessories for my phone?"


class PersonalizationTests(unittest.TestCase):
    def test_grounded_context_combines_preferences_state_and_episodes(self):
        battery = Evidence("battery", "commute", "1", "user", "I charged my phone with the power bank.", WHEN)
        generic = Evidence("generic", "work", "2", "assistant", "Some useful phone accessories.", WHEN)
        travel = Evidence("travel", "holiday", "3", "user", "Any suggestions for my next trip?", WHEN)
        topical = personalization_source_ids([battery, generic, travel], QUERY)
        self.assertEqual(topical, {"battery"})

        recharge = Event("recharge", "user", "Recharged on the commute.", WHEN, ("battery",))
        unrelated = Event("trip", "user", "Went on a trip.", WHEN, ("travel",))
        damage = Event("damage", "user", "Dropped a phone.", WHEN, ("drop",))
        self.assertEqual(personalization_events([unrelated, recharge, damage], QUERY, topical), (recharge, damage))

        preference = FactVersion("user", "phone case preference", "matte finish", WHEN, ("case",), kind="preference")
        state = FactVersion("user", "charging equipment", "10,000 mAh power bank", WHEN, ("battery",), kind="state")
        goal = FactVersion("user", "phone case", "buy tomorrow", WHEN, ("goal",), kind="goal")
        off_topic = FactVersion("user", "travel preference", "train", WHEN, ("travel",), kind="preference")
        assistant = FactVersion("assistant", "phone accessory", "wrist strap", WHEN, ("generic",))
        result = select_knowledge(
            [goal, off_topic, assistant, state, preference], QUERY, as_of=WHEN, context={},
            leads={"travel": 0, "generic": 1, "battery": 2}, personalization_leads={"battery": 2},
        )
        self.assertEqual(result.pairs, ((preference, None), (state, None)))

    def test_off_topic_or_inapplicable_context_does_not_become_a_fact(self):
        scoped = FactVersion(
            "user", "phone case", "rugged case", WHEN, ("case",),
            scope={"phone": "work"}, kind="constraint",
        )
        unrelated = FactVersion("user", "music preference", "classical", WHEN, ("music",), kind="preference")
        result = select_knowledge([scoped, unrelated], QUERY, as_of=WHEN, context={}, leads={"music": 0})
        self.assertFalse(result.pairs)
        self.assertFalse(result.unsupported)

        result = select_knowledge([scoped], QUERY, as_of=WHEN, context={"phone": "work"}, leads={})
        self.assertEqual(result.pairs, ((scoped, None),))
