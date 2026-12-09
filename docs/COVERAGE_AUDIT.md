# Full human-action coverage audit (2026-12-09)

## Method

1. Dump every 2p `seasons` match that has both actions and replay frames from
   `/var/lib/bgx/bgx.db`:

   ```bash
   mkdir -p /tmp/cov-all
   for id in $(sqlite3 /var/lib/bgx/bgx.db "select distinct match_id from match_actions a join matches m on m.id=a.match_id where m.game_id='seasons'"); do
     sqlite3 -json /var/lib/bgx/bgx.db "select state_seq, hex(snapshot) as snap from match_replay_frames where match_id='$id' order by state_seq" > /tmp/cov-all/$id.frames.json
     sqlite3 -json /var/lib/bgx/bgx.db "select seq, seat, payload from match_actions where match_id='$id' order by seq" > /tmp/cov-all/$id.actions.json
   done
   ```

2. Rebuild the state before action `seq` from the first frame offset:
   `state_seq = seq - min(action.seq)`. The frame at offset 0 is the state before
   the first recorded action.
3. Call `seasons.view(state, seat, true)` and `generateCandidatesV2(view, seat)`
   (cap 200), and compare canonical JSON.
   - **exact**: candidate equals the human action including `paidSources` /
     `paidElements` / `discountedElements` and `abilityKey`.
   - **loose**: same action after ignoring payment/declaration fields.
   - **structural**: no candidate of that shape; only these count as real gaps.

Run: `npx tsx --tsconfig tsconfig.runtime.json scripts/audit-coverage.ts --dir /tmp/cov-all`

## Result

- 118 matches, **15,636** recorded actions.
- **11,968** actions have a replay frame; **3,668** do not (replay capture starts
  after the first actions of those matches). Only the 11,968 are judgeable.
- exact **10,874 / 11,968 = 90.86%**
- exact + loose **11,839 / 11,968 = 98.92%**
- structural misses **129**, of which 62 are `resign` / `console-*` (not AI
  decisions); **67** are real decision-action gaps.

| type | eval | exact | loose | structural | no frame |
|---|---:|---:|---:|---:|---:|
| draft-pick | 1,387 | 1,387 | 0 | 0 | 613 |
| organize | 307 | 307 | 0 | 0 | 133 |
| draft-dice | 1,941 | 1,941 | 0 | 0 | 532 |
| summon | 1,159 | 976 | 182 | 1 | 401 |
| activate | 956 | 914 | 42 | 0 | 284 |
| resolve-choice | 3,397 | 2,939 | 399 | 59 | 850 |
| end-turn | 1,889 | 1,889 | 0 | 0 | 507 |
| transmute | 396 | 392 | 4 | 0 | 2 |
| transmute-batch | 319 | 0 | 312 | 7 | 97 |
| organize-reset | 3 | 3 | 0 | 0 | 1 |
| use-badge | 138 | 116 | 22 | 0 | 72 |
| summon-otus | 14 | 10 | 4 | 0 | 4 |
| resign | 5 | 0 | 0 | 5 | 17 |
| undo | 0 | 0 | 0 | 0 | 146 |
| console-* | 57 | 0 | 0 | 57 | 9 |

## What the 67 real structural misses are

- **`resolve-choice` 59**
  - `dragon_skull` sacrifice: C(n,3) > 200, so the human triple is beyond the
    candidate cap (the 200 cap is a design limit, not a missing action type).
  - `mirror_of_seasons` branch: human answer is
    `{id:'fire', amount:1, paidSources:[...]}`; generator only emits `{id}`.
  - remaining are other high-cardinality choice tails (card lists/subset combos).
- **`transmute-batch` 7**
  - BGX semantics: `elements` is the **target** distribution, `paidSources` is
    where the energy comes from. The generator currently emits source counts and
    no `paidSources`, so e.g. "6 air → 6 earth" is not represented.
- **`summon` 1**
  - A copied flex-cost card (`cardUid 62`, base card 31) was summoned with no
    payment declaration while the player had 0 reserve; generator only emits
    declared flex variants.

`loose` (965) are mostly the same actions with the payment declaration dropped:
`transmute-batch` 312, `resolve-choice` 399, `summon` 182, `activate` 42,
`use-badge` 22, `transmute` 4, `summon-otus` 4.

## BGX vs BGA action definitions

The BGA adapter (`scripts/bga_action_adapter.py`) emits the same JSON schema as
BGX (`type` + fields), but the BGA log does not contain every BGX parameter:

| action | BGA → BGX | consistency |
|---|---|---|
| `draft-pick` | pack + chosen uid | **exact**; matches the candidate generator (88,704 records) |
| `use-badge` 2/3 | badge_type | **exact** (14,117 records) |
| `draft-dice` | die id → index | partial; BGA dice order vs BGX order unverified |
| `summon` / `summon-otus` | card id | partial; no `paidElements` / `paidSources` |
| `activate` | card id | partial; no `abilityKey` |
| `use-badge` 1/4 | badge_type only | partial; no `fromElements`/`toElements`/`dieId` |
| effect card picks, `keepPowerCard`, `pickLibraryCards`, `organize` | — | dropped; no reliable BGX shape |

So: **schema-compatible, not semantically exact**. Only 102,821 of the 546,152
records are exact training labels (draft + badge 2/3). The other 443,331 are
partial and need candidate matching, field masking, or auxiliary losses; they
must not be fed as full action labels.

## Caveats

- 3,668 actions cannot be judged without a pre-action snapshot.
- The 200-candidate cap is a policy choice; some human choices in large combo
  spaces are outside it by construction.
- `resign` / `undo` / `console-*` are excluded from AI-decision coverage.
