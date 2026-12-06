#!/usr/bin/env python3
"""Fit a Bradley-Terry card preference model from BGA draft choices.

Each pick is a choice from the visible pack; the model learns one latent value per
BGX card. This is a descriptive model of human draft preferences, NOT a claim
that the card is strong (draft order also reflects context and player skill).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import zlib


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def softmax(vals):
    m = max(vals)
    ex = [math.exp(v - m) for v in vals]
    s = sum(ex)
    return [x / s for x in ex]


def spearman(a, b):
    # average ranks for ties
    def ranks(xs):
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    ra, rb = ranks(a), ranks(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va and vb else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draft", default="data/bga/draft.ndjson")
    ap.add_argument("--cards", default="data/bga/cards.json")
    ap.add_argument("--out", default="data/bga/draft-model.json")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--l2", type=float, default=2e-4)
    args = ap.parse_args()

    cards = {c["id"]: c for c in json.load(open(args.cards))["cards"]}
    rows = [r for r in load_jsonl(args.draft) if len(r.get("pack", [])) >= 2]
    if not rows:
        raise SystemExit("no draft rows")
    rows.sort(key=lambda r: (r["game"], r["player"], r["pos"]))
    def split(r):
        return zlib.crc32(str(r["game"]).encode()) % 5

    train = [r for r in rows if split(r) != 0]
    test = [r for r in rows if split(r) == 0]
    ids = sorted({c for r in rows for c in r["pack"] if c in cards})
    v = {i: 0.0 for i in ids}

    def evaluate(data):
        ll = 0.0
        correct = 0
        n = 0
        for r in data:
            pack = [c for c in r["pack"] if c in v]
            if not pack:
                continue
            probs = softmax([v[c] for c in pack])
            chosen = r["card"]
            if chosen not in pack:
                continue
            p = probs[pack.index(chosen)]
            ll -= math.log(max(p, 1e-12))
            if pack[probs.index(max(probs))] == chosen:
                correct += 1
            n += 1
        return {"n": n, "logLoss": round(ll / n, 4) if n else None, "top1": round(correct / n, 4) if n else None}

    for epoch in range(args.epochs):
        lr = args.lr * (1.0 - epoch / (args.epochs + 1))
        for r in train:
            pack = [c for c in r["pack"] if c in v]
            chosen = r["card"]
            if chosen not in pack:
                continue
            probs = softmax([v[c] for c in pack])
            for c, p in zip(pack, probs):
                v[c] += lr * ((1.0 if c == chosen else 0.0) - p) - lr * args.l2 * v[c]
        # center to avoid drift
        mean = sum(v.values()) / len(v)
        for c in v:
            v[c] -= mean
        print(f"epoch {epoch + 1}: test {evaluate(test)}", flush=True)

    # Baseline: v3 draft value ranking.
    def v3_pick(pack):
        return max(pack, key=lambda c: cards[c]["v3Draft"])

    v3_correct = 0
    v3_ll = 0.0
    n = 0
    for r in test:
        pack = [c for c in r["pack"] if c in cards]
        chosen = r["card"]
        if chosen not in pack:
            continue
        n += 1
        if v3_pick(pack) == chosen:
            v3_correct += 1
        # softmax over v3 value as a rough baseline
        probs = softmax([cards[c]["v3Draft"] / 5.0 for c in pack])
        v3_ll -= math.log(max(probs[pack.index(chosen)], 1e-12))

    metrics = evaluate(test)
    human_vals = [v[c] for c in ids]
    v3_vals = [cards[c]["v3Draft"] for c in ids]
    out = {
        "rows": len(rows),
        "train": len(train),
        "test": len(test),
        "cards": len(ids),
        "humanModel": metrics,
        "baselineV3": {
            "n": n,
            "top1": round(v3_correct / n, 4) if n else None,
            "logLoss": round(v3_ll / n, 4) if n else None,
        },
        "spearmanV3": round(spearman(human_vals, v3_vals), 4),
        "values": {str(c): round(v[c], 4) for c in ids},
        "topHuman": [
            {
                "id": c,
                "name": cards[c]["nameEn"],
                "value": round(v[c], 4),
                "v3": cards[c]["v3Draft"],
                "v3Rank": None,
            }
            for c in sorted(ids, key=lambda x: v[x], reverse=True)[:30]
        ],
        "topNegative": [
            {
                "id": c,
                "name": cards[c]["nameEn"],
                "value": round(v[c], 4),
                "v3": cards[c]["v3Draft"],
            }
            for c in sorted(ids, key=lambda x: v[x])[:20]
        ],
    }
    order = sorted(ids, key=lambda c: cards[c]["v3Draft"], reverse=True)
    rank = {c: i + 1 for i, c in enumerate(order)}
    for item in out["topHuman"]:
        item["v3Rank"] = rank[item["id"]]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("rows", "cards", "humanModel", "baselineV3", "spearmanV3")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
