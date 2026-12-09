# BGA → BGX Action Adapter

`scripts/bga_action_adapter.py` turns a BGA `alpha_seasons` log into records
whose `action` field has the same shape as `bgx_seasons`' `SeasonsAction`.
It is **not** a replay tool: BGA and BGX are different implementations, and
BGA does not record payment sources, ability keys or badge element choices.
The adapter therefore emits an action only when the BGA event names it, marks
what is missing, and drops the rest.

The one mapping the trainer really needs is **pack → choice**:
`pickPowerCard` becomes `{"type":"draft-pick","cardUid":N}` with the visible
pack attached. That mapping is exact and is rebuilt with the same pack flow as
`bga_draft_samples.py` (including the ninth `nextchoice` pick).

## Mapping

| BGA event | BGX action | Confidence | Notes |
|---|---|---|---|
| `pickPowerCard` (draft) | `draft-pick {cardUid}` | exact | `context.pack` is the reconstructed visible pack (9..1 cards) |
| `chooseDie` | `draft-dice {dieIndex}` | partial | die id is exact; index assumes the BGX dice array has the same order (`missing: bgxDiceOrder`) |
| `summon` | `summon {cardUid}` | partial | payment omitted (`paidElements`, `paidSources`) |
| `summon` with `fromOtus` | `summon-otus {cardUid}` | partial | same |
| `active` | `activate {cardUid}` | partial | `abilityKey` / `paidSources` omitted |
| `bonusUsed` id 2 | `use-badge {badgeType:2}` | exact | transmute +1 badge |
| `bonusUsed` id 3 | `use-badge {badgeType:3}` | exact | summoning gauge +1 |
| `bonusUsed` id 1 | `use-badge {badgeType:1}` | partial | `fromElements` / `toElements` missing |
| `bonusUsed` id 4 | `use-badge {badgeType:4}` | partial | `dieId` missing |

Everything else is counted under `stats.dropped_*` or `stats.unmapped_*` and
not emitted. Important drops:

* `pickPowerCard` that is not a draft pick (card effect choice) — BGX would
  need the current `pendingChoice` kind, which BGA does not expose.
* `keepPowerCard`, `pickLibraryCards` — no matching BGX action type.
* `placeMyInLibrarynew` — BGA's yearly keep-3 step is not BGX `organize`
  (BGX organizes once, after the whole draft, into hand/library2/library3).
* `discardFromTableau`, `ravenCopy`, `replaceOrb`, `rerollDice`,
  `removeFromChoice`, `cursedTreatise` — effects or UI choices, not actions.
* `end-turn` — BGA does not emit it; the active player just changes.

## Record shape

```json
{
  "game": "674842902",
  "seq": 13,
  "phase": "draft",
  "player": "89976621",
  "seat": 0,
  "pos": 1,
  "action": {"type": "draft-pick", "cardUid": 27},
  "context": {
    "pack": [56, 89, 61, 11, 27, 56, 51, 82, 29],
    "chosenBga": "27",
    "owned": [],
    "bgxCompatible": false,
    "flowOk": true
  },
  "confidence": "exact",
  "missing": []
}
```

* `seq` is the event order in the BGA log (the ninth pick keeps its original
  `nextchoice` sequence number).
* `phase` is `draft` or `play`; `pos` is the draft position (1..9) and is
  `null` for play actions.
* `context.pack` is what the player saw, in BGX uid space. Duplicate types are
  legal in BGA; `bgxCompatible` is `false` when the pack or `owned` contains a
  duplicate that the BGX single-copy deck cannot represent.
* `missing` lists fields the BGA event did not provide. A partial record is
  still a valid BGX action JSON, but it is **not** guaranteed to be accepted by
  the engine without later choices (e.g. paying for a flexible-cost summon).

## Usage

```bash
# one game, inspect
python3 scripts/bga_action_adapter.py --game-id 674842902 --stdout

# pilot: first 1000 games with actions
python3 scripts/bga_action_adapter.py --limit 1000 \
  --out data/bga/actions.ndjson --summary data/bga/actions_summary.json

# full archive (all 2p games)
python3 scripts/bga_action_adapter.py \
  --out data/bga/actions.ndjson --summary data/bga/actions_summary.json

# exact-only (draft picks + badges 2/3); drops every partial
python3 scripts/bga_action_adapter.py --limit 1000 --exact-only \
  --out data/bga/actions_exact.ndjson --summary data/bga/actions_exact_summary.json
```

Data files live under `data/bga/` and are git-ignored. `--stdout` prints one
JSON object with `summary` and `records`, useful for a single game.

## Validation

`validate()` is applied before writing:

* every `draft-pick` has `cardUid` in `context.pack` and
  `len(pack) == 10 - pos`;
* uids are 1..94;
* `draft-dice` index is 0..7;
* badge types are 1..4.

`scripts/test_bga_action_adapter.py` covers draft mapping, effect-pick
dropping, badge fields, summon/activate and die-id mapping.

## Pilot (1,000 games)

`--limit 1000`: 109,863 records from 17,910 draft picks (995 complete drafts),
48 s single-core; 20,595 exact / 89,268 partial.

| Action | Count | Exact | Partial |
|---|---:|---:|---:|
| `draft-pick` | 17,910 | 17,910 | 0 |
| `draft-dice` | 36,238 | 0 | 36,238 |
| `summon` | 28,454 | 0 | 28,454 |
| `summon-otus` | 557 | 0 | 557 |
| `activate` | 22,917 | 0 | 22,917 |
| `use-badge` | 3,787 | 2,685 | 1,102 |

Dropped: 14,063 effect picks, 7,725 `discardFromTableau`, 6,072
`placeMyInLibrarynew`, 5,385 `keepPowerCard`, 3,015 `removeFromChoice`, 2,938
`replaceOrb`, 2,819 `rerollDice`, 1,990 `pickLibraryCards`, 526 `ravenCopy`,
137 `cursedTreatise`; 712 events had a BGA card type with no BGX uid.

The adapter also reports draft-quality counters from
`bga_draft_samples.parse_draft`: `duplicate_pack_type` 1,989,
`flow_mismatch` 61, `ignored_not_in_pack` 39, `missing_pack` 63,
`incomplete_player` 5.

## Full archive

`--out data/bga/actions.ndjson`: 7,999 JSON files, 4,946 games with actions,
**546,152 records** (131 MB), 302 s single-core, peak RSS ~380 MB.

| Action | Count | Exact | Partial |
|---|---:|---:|---:|
| `draft-pick` | 88,704 | 88,704 | 0 |
| `draft-dice` | 182,006 | 0 | 182,006 |
| `summon` | 141,258 | 0 | 141,258 |
| `summon-otus` | 2,123 | 0 | 2,123 |
| `activate` | 112,947 | 0 | 112,947 |
| `use-badge` | 19,114 | 14,117 | 4,997 |

Draft coverage matches step 1 exactly: 4,928 complete drafts, 88,704 picks.
Dropped: 68,747 effect picks, 37,536 `discardFromTableau`, 29,994
`placeMyInLibrarynew`, 26,864 `keepPowerCard`, 15,093 `rerollDice`, 14,757
`removeFromChoice`, 13,878 `replaceOrb`, 9,842 `pickLibraryCards`, 2,085
`ravenCopy`, 689 `cursedTreatise`; 2,784 events had no BGX uid.

## Limits

* This is a **translation**, not a replay. Do not assume the action sequence
  drives the BGX engine to the same state.
* BGA draft packs can contain the same card type twice; the BGX deck has one
  copy per printed card. Use `bgxCompatible` (or the strict draft file) when
  training on a single-copy state.
* `summon` / `activate` / badges 1 and 4 are card-level records. Payment and
  ability choices must be generated later (e.g. by the policy candidate
  generator) if the trainer needs full actions.
* Dice index ordering is unverified without BGX state; train on the die id in
  `context` if the index matters.
