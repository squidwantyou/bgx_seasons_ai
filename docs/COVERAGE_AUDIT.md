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

## 2026-12-13 04:00 复测（208 局 / 23,896 动作）：transmute-batch 补 `paidSources`

重跑生产库全量（208 局 vs 上次 118 局；同脚本同口径）：

| 指标 | 本次 | 上次（118 局） |
|---|---|---|
| 可判动作 | 20,138 | 11,968 |
| exact | **18,826 = 93.48%** | 10,874 = 90.86% |
| 含 loose | 19,954 = **99.09%** | 11,839 = 98.92% |
| 无快照 | 3,758 | 3,668 |

改动只有一处：`src/policy/candidates-v2.ts` 的 `transmuteBatchCandidates` 现在按可见储备逐槽生成 `paidSources`（先储备区 `reserve`，再 `reserve_slot` 卡上的 `card` 来源；单枚能量再补 1..4 号槽的等价候选）。依据：560 条人类 `transmute-batch` 里 500 条带 `paidSources`，且全部为 `source:'reserve'`；旧生成器只发 `elements`，所以该类 exact 恒为 0、447 条只能 loose 命中。

- `transmute-batch`：exact **0 → 389** / 560，loose 447 → 58。
- 剩余 58 条 loose 是人类对「同种元素多枚」选了非连续槽位（如 2 枚拿 slot 1+2，或跨卡/储备混合），属于槽位排列而非语义缺口；继续枚举会让候选数（配额 64）挤掉其他 batch 组合，先不做。
- 其余类别与上次同口径无变化：`summon` 299 loose 全部带 `discountedElements`（flex 牌 UI 会带 `[]`，但并非所有 flex 召唤都带，统一补会让 5 条精确匹配反而掉 loose，故回退）；`resolve-choice` 655 loose 中的结构性缺口仍是 `dragon_skull` C(n,3)>200、`mirror` 带金额/支付、妖精石碑 partial。
- 新增测试 `test/candidates-v2.test.ts`「transmute-batch：按储备槽位补 paidSources」。`npx vitest run` 105/106 通过；唯一失败是 `test/candidates.test.ts` 的 v1 golden snapshot，clean HEAD 上同样失败（既有问题，与本改动无关）。
