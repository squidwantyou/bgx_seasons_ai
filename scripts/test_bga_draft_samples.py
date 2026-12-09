#!/usr/bin/env python3
"""Unit tests for the BGA draft reconstruction (no archive needed)."""
from __future__ import annotations

import collections
import unittest

from bga_draft_samples import parse_draft


def card(cid, ctype):
    return {"id": str(cid), "type": str(ctype)}


def ev(t, **args):
    return {"type": t, "args": args}


def make_game(types1=None, types2=None):
    """Two-player draft where each round's pack is the opponent's previous pack."""
    if types1 is None:
        types1 = list(range(1, 10))
    if types2 is None:
        types2 = list(range(11, 20))
    packs = {
        "1": [[card(i + 1, t) for i, t in enumerate(types1)]],
        "2": [[card(100 + i + 1, t) for i, t in enumerate(types2)]],
    }
    picks = {"1": [], "2": []}
    for r in range(1, 10):
        picked = {"1": packs["1"][r - 1][0], "2": packs["2"][r - 1][0]}
        pieces = {"1": {"pack": packs["1"][r - 1], "picked": picked["1"]},
                  "2": {"pack": packs["2"][r - 1], "picked": picked["2"]}}
        picks["1"].append(pieces["1"])
        picks["2"].append(pieces["2"])
        if r < 9:
            packs["2"].append([c for c in packs["1"][r - 1] if c["id"] != picked["1"]["id"]])
            packs["1"].append([c for c in packs["2"][r - 1] if c["id"] != picked["2"]["id"]])

    logs = []
    for r in range(1, 10):
        for p in ("1", "2"):
            logs.append({"channel": f"/player/p{p}", "data": [
                ev("newCardChoice", cards=picks[p][r - 1]["pack"]),
            ]})
            loc = "nextchoice" if r == 9 else "choice"
            pc = dict(picks[p][r - 1]["picked"], location=loc)
            logs.append({"channel": f"/player/p{p}", "data": [
                ev("pickPowerCard", card=pc, **({"fromChoice": True} if loc == "choice" else {})),
            ]})
        if r == 3:
            # An effect pick that names a card outside the draft pack.
            logs.append({"channel": "/player/p1", "data": [
                ev("pickPowerCard", card=dict(card(999, 222), location="choice"), fromChoice=True),
            ]})
    for p in ("1", "2"):
        logs.append({"channel": f"/player/p{p}", "data": [ev("placeMyInLibrarynew")]})
    logs += [
        {"channel": "/table/t1", "data": [ev("firstPlayer", player_id="1")]},
        {"channel": "/table/t1", "data": [ev("updateScores", scores={"1": "150", "2": "120"})]},
        {"channel": "/table/t1", "data": [ev("simpleNode", log="p1 wins!", player_name="a")]},
        {"channel": "/table/t1", "data": [ev("timeProgression", year=3, month=12)]},
    ]
    raw = {"data": {"players": [{"id": "1", "name": "a"}, {"id": "2", "name": "b"}], "logs": logs}}
    return raw


class DraftSamplesTest(unittest.TestCase):
    def test_complete_game_and_effect_pick(self):
        stats = collections.Counter()
        rows = parse_draft(make_game(), "g1", stats)
        self.assertIsNotNone(rows)
        self.assertEqual(len(rows), 18)
        self.assertEqual(stats["ignored_not_in_pack"], 1)
        for row in rows:
            self.assertEqual(len(row["pack"]), 10 - row["pos"])
            self.assertIn(row["chosen"], row["pack"])
            self.assertEqual(len(row["owned"]), row["pos"] - 1)
            self.assertTrue(row["flowOk"])
            self.assertTrue(row["bgxCompatible"])
        nine = [r for r in rows if r["player"] == "1"]
        self.assertEqual([r["pos"] for r in nine], list(range(1, 10)))
        self.assertEqual(nine[-1]["pack"], [nine[-1]["chosen"]])
        self.assertTrue(all(r["win"] is True for r in nine))
        self.assertTrue(all(r["player"] == "2" or r["first"] for r in nine))

    def test_duplicate_type_is_flagged_but_kept(self):
        stats = collections.Counter()
        rows = parse_draft(make_game(types1=[1, 1, 2, 3, 4, 5, 6, 7, 8]), "g2", stats)
        self.assertIsNotNone(rows)
        first = [r for r in rows if r["player"] == "1"][0]
        self.assertTrue(first["dupTypes"])
        self.assertFalse(first["bgxCompatible"])
        self.assertEqual(len(rows), 18)


if __name__ == "__main__":
    unittest.main()
