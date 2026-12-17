# Candidate generator v2

`src/policy/candidates-v2.ts` turns a `SeasonsGameView` into a bounded,
canonical list of legal `SeasonsAction`s. It is the input layer for the
neural policy: the network scores candidates, it never invents actions.

The v1 generator was a minimal responder (`card_list` took the first `keep`,
`sacrifice_cards` took one card, no `summon-otus` / `transmute-batch` /
`organize-reset`, no payment variants). v2 keeps the same view-only contract
but enumerates every real action and every pending-choice kind.

## API

```ts
generateCandidatesV2(view, seat, limit = 200): Candidate[]
// Candidate = { action, key, kind, exact }
generateActionsV2(view, seat): SeasonsAction[]
```

`key` is `stableStringify(action)`; `kind` is the action type (or the pending
choice kind for `resolve-choice`). Output is deduped and capped per action
type, so the same view always yields the same list.

## Coverage

* Actions: `draft-pick`, `organize`, `organize-all`, `organize-reset`, `draft-dice`,
  `summon`, `summon-otus`, `activate`, `transmute`, `transmute-batch`,
  `use-badge` 1–4, `end-turn`.
* Choices: `element_alloc`, `element_pick`, `element_multi`, `card_list`,
  `card_pick`, `multi_player_pick`, `sacrifice_cards`, `branch`,
  `month_advance`, `energy_discard`, `energy_swap`.
* Local entry checks for cards 54/68/83 live in the generator (the engine's
  `summonError` only covers payment).
* Payment variants: summon/activate get a small set of reserve-first /
  card-first / balanced splits; flexible-cost cards only emit declared
  variants (the engine rejects the bare action).
* `organize` emits all 84 combinations (legacy one-year-at-a-time flow).
  `organize-all` enumerates all 1,680 3×3 partitions and keeps the top 128 by
  the beam score `Σ(yearIndex × draftIndex)` (humans organize close to draft
  order), with each year's uids sorted ascending so year-internal click order
  is canonical; the dragon-skull sacrifice emits all C(n,3) combinations; `element_alloc` / `energy_discard` / `energy_swap`
  enumerate bounded integer allocations plus pure/uniform/greedy extremes.

Quotas (`KIND_CAP`): end-turn 1, draft 9, organize 128, organize-all 128, reset 1, dice 5,
summon 80, otus 40, activate 80, transmute 4, batch 64, badge 12,
resolve-choice 200; global limit 200.

## Offline coverage audit

Using five finished 2p matches (989 human decisions) from the production DB,
with the state reconstructed from `match_replay_frames` (`state_seq =
action.seq - min(seq)`), a human action is "covered" when its normalized
payload is in the candidate list (payment sources, `paidSources`, `dieId`
and `abilityKey` ignored):

| action | hit / total |
|---|---|
| draft-pick | 90/90 |
| organize | 21/21 |
| draft-dice | 173/173 |
| summon | 101/101 |
| summon-otus | 2/2 |
| activate | 72/72 |
| transmute | 68/68 |
| transmute-batch | 25/25 |
| use-badge | 10/10 |
| end-turn | 172/172 |
| resolve-choice | 247/247 |
| **total** | **989/989 (100%)** |

For `organize-all` (feedback #155, 2026-12-17): the 200 global cap is shared
with legacy `organize` (84) and `organize-reset` (1), so a fresh organize
view emits 115 `organize-all` candidates. On the 91 human `organize-all`
actions from 77 production matches, the draft-order beam covers **51/91
exact** (the earlier card-value beam covered 12/91). Year-internal uid order
is sorted ascending in both candidates and BC matching; swapping year slots
remains a mismatch.

The 989 decisions are a smoke sample, not the full 15k corpus. Two misses in
the first pass were fixed: one three-colour `transmute-batch` was cut by the
per-type quota (32→64), and one `element_alloc` (Vampiric Crown, amount 10)
needed balanced-remainder variants. The full 15k audit is still pending.

## Tests

`test/candidates-v2.test.ts`: draft, organize + reset, dice + badge 3,
transmute/batch/end-turn, otus offer. `pnpm test` runs them with the rest of
the suite.

## Known limits

* `exact` is currently always `true`: every candidate is accepted by the
  engine for the view it came from. It does not mean "matches a human".
* The generator is view-only and does not search; it does not simulate the
  opponent or replay the match.
* The engine lock must be refreshed after upstream engine changes
  (`pnpm check:engine:write`).
