#!/usr/bin/env python3
"""Fit a card -> win-probability model from BGA game outcomes.

Cards are identified by their BGX printed id. The model is intentionally simple:
one coefficient per card, plus a first-player term. It controls for the fact that
both players' packs are complementary, but cannot remove player-skill confounding.
"""
from __future__ import annotations

import argparse
import json
import math
import zlib


def load(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def sigmoid(x):
    if x > 30:
        return 1.0
    if x < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="data/bga/games.ndjson")
    ap.add_argument("--out", default="data/bga/outcome-model.json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--l2", type=float, default=0.003)
    args = ap.parse_args()

    games = list(load(args.games))
    ids = sorted({c for g in games for p in g["players"] for c in p["picks"]})
    idx = {c: i for i, c in enumerate(ids)}
    rows = []
    for g in games:
        ps = g["players"]
        if len(ps) != 2 or any(not p["picks"] for p in ps):
            continue
        cards = [p["picks"] for p in ps]
        # skip malformed (only 3 games)
        if any(len(c) < 2 for c in cards):
            continue
        x = [0.0] * len(ids)
        for p, cs in enumerate(cards):
            for c in cs:
                x[idx[c]] += 1.0 if p == 0 else -1.0
        y = 1.0 if ps[0]["winner"] else 0.0
        # first player advantage belongs to the player who started
        first = 0.0
        if g.get("firstSeat") is not None:
            first = 1.0 if g["firstSeat"] == 0 else -1.0
        rows.append((x, y, first))
    train = [r for r in rows if zlib.crc32(str(r).encode()) % 5 != 0]
    test = [r for r in rows if zlib.crc32(str(r).encode()) % 5 == 0]
    w = [0.0] * len(ids)
    b = 0.0
    for epoch in range(args.epochs):
        lr = args.lr * (1.0 - epoch / (args.epochs + 2))
        for x, y, first in train:
            z = b + 0.02 * first + sum(wi * xi for wi, xi in zip(w, x))
            p = sigmoid(z)
            err = y - p
            b += lr * err
            for i, xi in enumerate(x):
                if xi:
                    w[i] += lr * (err * xi - args.l2 * w[i])
        mean = sum(w) / len(w)
        w = [x - mean for x in w]
        if (epoch + 1) % 10 == 0:
            loss = 0.0
            acc = 0
            n = 0
            for x, y, first in test:
                p = sigmoid(b + 0.02 * first + sum(wi * xi for wi, xi in zip(w, x)))
                loss -= y * math.log(max(p, 1e-9)) + (1 - y) * math.log(max(1 - p, 1e-9))
                acc += (p >= 0.5) == (y >= 0.5)
                n += 1
            print(f"epoch {epoch + 1}: n={n} logLoss={loss/n:.4f} acc={acc/n:.4f}", flush=True)
    values = {str(c): round(w[i], 4) for c, i in idx.items()}
    out = {
        "games": len(rows),
        "cards": len(ids),
        "firstPlayerCoef": round(b, 4),
        "values": values,
        "top": sorted(
            [{"id": int(c), "value": v} for c, v in values.items()], key=lambda x: -x["value"]
        )[:30],
        "bottom": sorted(
            [{"id": int(c), "value": v} for c, v in values.items()], key=lambda x: x["value"]
        )[:30],
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("games", "cards", "firstPlayerCoef")}, indent=1))


if __name__ == "__main__":
    main()
