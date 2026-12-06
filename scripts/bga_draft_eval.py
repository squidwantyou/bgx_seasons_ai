#!/usr/bin/env python3
"""Compare BGX v3 draft scoring with BGA human draft choices.

This is an offline screen, not an end-to-end strength test. It ignores the
dynamic macro/pair/time context (which is small during the draft) and is meant
to catch gross misrankings before spending hours in self-play.
"""
from __future__ import annotations

import argparse
import json
import math
import zlib
from pathlib import Path


def rows(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def softmax(xs):
    m = max(xs)
    ex = [math.exp(x - m) for x in xs]
    s = sum(ex)
    return [x / s for x in ex]


def score_cards(cards, params):
    a = params["base"]["actions"]
    w = params["base"]["weights"]
    base_cards = params["base"].get("cards", {})
    out = {}
    for cid, c in cards.items():
        est = c["estimate"]
        v = (
            est["points"] * w["cardPoints"]
            + est["crystals"] * w["crystal"]
            + est["energy"] * w["energy"]
            + est["draw"] * w["hand"]
            + est["activations"] * a["activationPresenceValue"]
            + est["reserveSlots"] * w["energy"] * a["reserveSlotValue"]
            + est["gauge"] * a["gaugeCardValue"]
            + base_cards.get(str(cid), {}).get("value", 0.0)
        )
        d = v - est["cost"] * a["draftCostPenalty"] + base_cards.get(str(cid), {}).get("draft", 0.0)
        out[cid] = d
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default="data/bga/draft.ndjson")
    ap.add_argument("--cards", default="data/bga/cards.json")
    ap.add_argument("--genome", default="data/evolve-v3/champion.json")
    ap.add_argument("--human-model", default="data/bga/draft-model.json")
    ap.add_argument("--split", type=float, default=0.2)
    args = ap.parse_args()

    cards = {c["id"]: c for c in json.load(open(args.cards))["cards"]}
    params = json.load(open(args.genome))["params"]
    human = json.load(open(args.human_model))["values"]
    base = score_cards(cards, params)
    all_rows = [r for r in rows(args.draft) if len(r.get("pack", [])) >= 2]
    test = [r for r in all_rows if zlib.crc32(str(r["game"]).encode()) % 5 == 0]

    def evaluate(extra_scale=0.0, extra=None):
        n = 0
        top1 = 0
        ll = 0.0
        agree_human = 0
        for r in test:
            pack = [c for c in r["pack"] if c in cards]
            chosen = r["card"]
            if chosen not in pack:
                continue
            vals = []
            for c in pack:
                s = base[c] + extra_scale * human.get(str(c), 0.0)
                if extra:
                    s += extra.get(c, 0.0)
                vals.append(s)
            probs = softmax([v / 5.0 for v in vals])
            ll -= math.log(max(probs[pack.index(chosen)], 1e-12))
            best = pack[vals.index(max(vals))]
            top1 += best == chosen
            hp = max(pack, key=lambda c: human.get(str(c), 0.0))
            agree_human += best == hp
            n += 1
        return {"n": n, "top1": round(top1 / n, 4), "logLoss": round(ll / n, 4), "agreeHuman": round(agree_human / n, 4)}

    print("v3 champion:", evaluate())
    print("human model:", evaluate(extra_scale=0.0, extra={c: human.get(str(c), 0.0) * 100 for c in cards}))
    for scale in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0):
        print(f"human prior scale {scale}:", evaluate(extra_scale=scale))


if __name__ == "__main__":
    main()
