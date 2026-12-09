#!/usr/bin/env python3
"""Unit tests for the BGA -> BGX action adapter (no archive needed)."""
from __future__ import annotations

import unittest

from bga_action_adapter import (
    adapt_game,
    map_activate,
    map_bonus,
    map_choose_die,
    map_summon,
    validate,
)
from test_bga_draft_samples import make_game


class DraftActionsTest(unittest.TestCase):
    def test_draft_picks_become_draft_pick(self):
        records, _stats = adapt_game(make_game(), "g1")
        draft = [r for r in records if r["phase"] == "draft"]
        self.assertEqual(len(draft), 18)
        for r in draft:
            self.assertEqual(r["action"]["type"], "draft-pick")
            self.assertEqual(r["confidence"], "exact")
            self.assertEqual(len(r["context"]["pack"]), 10 - r["pos"])
            self.assertIn(r["action"]["cardUid"], r["context"]["pack"])
            self.assertIsNotNone(r["seq"])
        validate(records)
        self.assertEqual(len({r["seq"] for r in draft}), 18)

    def test_effect_pick_is_dropped(self):
        _records, stats = adapt_game(make_game(), "g1")
        self.assertEqual(stats["dropped_effect_pick"], 1)


class MappingTest(unittest.TestCase):
    def test_badge_fields(self):
        one, err = map_bonus({"bonus_id": "1", "bonus_name": "Exchange 2 energies"})
        self.assertIsNone(err)
        self.assertEqual(one["action"], {"type": "use-badge", "badgeType": 1})
        self.assertEqual(one["confidence"], "partial")
        self.assertIn("fromElements", one["missing"])

        two, err = map_bonus({"bonus_id": "2", "bonus_name": "Transmute (+1)"})
        self.assertIsNone(err)
        self.assertEqual(two["confidence"], "exact")
        self.assertEqual(two["missing"], [])

        three, err = map_bonus({"bonus_id": 3})
        self.assertIsNone(err)
        self.assertEqual(three["action"]["badgeType"], 3)
        self.assertEqual(three["confidence"], "exact")

        four, err = map_bonus({"bonus_id": "4"})
        self.assertIsNone(err)
        self.assertEqual(four["confidence"], "partial")
        self.assertIn("dieId", four["missing"])

        self.assertIsNone(map_bonus({"bonus_id": "9"})[0])
        self.assertEqual(map_bonus({"bonus_id": "x"})[1], "unknown_bonus")

    def test_summon_and_activate(self):
        got, err = map_summon({"card": {"type": "33"}})
        self.assertIsNone(err)
        self.assertEqual(got["action"], {"type": "summon", "cardUid": 33})
        self.assertEqual(got["confidence"], "partial")
        self.assertIn("paidSources", got["missing"])

        otus, _ = map_summon({"card": {"type": "301"}, "fromOtus": True})
        self.assertEqual(otus["action"]["type"], "summon-otus")
        self.assertEqual(otus["action"]["cardUid"], 94)

        act, err = map_activate({"card": {"type": "32"}})
        self.assertIsNone(err)
        self.assertEqual(act["action"], {"type": "activate", "cardUid": 32})
        self.assertIn("abilityKey", act["missing"])

        self.assertIsNone(map_summon({"card": {"type": "999"}})[0])

    def test_die_id_to_index(self):
        got, err = map_choose_die({"die": "5", "die_type": "154"}, ["3", "4", "5"])
        self.assertIsNone(err)
        self.assertEqual(got["action"], {"type": "draft-dice", "dieIndex": 2})
        self.assertEqual(got["confidence"], "partial")

        self.assertIsNone(map_choose_die({"die": "9"}, ["3", "4", "5"])[0])
        self.assertIsNone(map_choose_die({"die": "3"}, [])[0])


if __name__ == "__main__":
    unittest.main()
