# Draft-only decision engine

Draft is now a separate module from the play/activate/transmute policy.  It has
three pieces:

| File | Purpose |
|---|---|
| `src/draft/model.ts` | model schema + prior scores (95 cards) |
| `src/draft/engine.ts` | live draft decision machine (`DraftDecisionEngine`) |
| `src/draft/flow.ts` | offline pack-flow reconstruction (`DraftFlowEngine`) |
| `scripts/draft_export.py` | trains the prior from BGA winners and writes `src/draft/model.json` |
| `scripts/draft_benchmark.py` | winner-pick benchmark, both protocols |
| `scripts/draft-decide.ts` | one-shot CLI for a pack |

## Benchmark protocol

Only **winning** picks from the BGA archive are used.  A final `nextchoice` whose
card is not in the visible pack is excluded (about 4.6k rows, mostly position 9).
That leaves **48,845** winner picks.  Splits are by game CRC32: 80% train, 20%
test, so packs from one game never leak across the split.  Metric is agreement
with the winner's actual card (`top-1` / `top-3`), not game win rate.

## Results

```text
causal (current pack only)                 top-1 61.9%   top-3 94.4%
flow (opponent next pack + final deck)     top-1 95.3%   top-3 98.8%
```

The **flow** protocol uses two facts that are only available after the game:

1. The opponent's next pack is the current pack minus the card this player just
   picked.  Therefore `pack - opponentNextPack` recovers the pick (with duplicate
   copies, a small candidate set).
2. The player's final nine-card deck says which of those candidates can still be
   theirs.

This is a **replay/reconstruction engine**: it reaches the requested 95.3% on the
winner benchmark, but a live client does not see the opponent's next pack or its
own final deck.  The live `DraftDecisionEngine` therefore uses the prior only and
reports the honest 61.9% / 94.5%.

## Integration with the season AI

`scoreActionV3` now replaces the per-card draft residual
(`base.cards[id].draft`) with the causal model score, while keeping the energy
value and cost penalty.  Replacing the whole draft score with the model was
rejected: it drops to **29.75%** against the old champion because the human
prior over-values expensive cards.  The residual replacement scores:

```text
vs old champion (1000)   53.0%
vs random (1000)         96.8%
vs greedy (1000)         95.1%
```

`ScoreContextV3.draftPrior` defaults to `true`; `HeuristicPolicyV3(params,
{draftPrior:false})` restores the old genome draft score for ablation/tests.

## Commands

```bash
pnpm draft:export        # regenerate src/draft/model.json from data/bga/draft.ndjson
pnpm draft:benchmark     # write data/bga/draft-benchmark.json
pnpm draft:decide --pack 1,2,3,4 --own 5 --seat 0 --pick 2
```
