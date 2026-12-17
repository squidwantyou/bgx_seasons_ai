# BC 样本导出

把生产库已有对局的 `match_replay_frames` + `match_actions` 变成人类行为克隆（BC）样本：决策前 view、候选集、人类动作索引、以及该座位当时可见的轮抽知识。不重新跑对局，不读隐藏状态。

## 组成

- `src/training/bc-export.ts`
  - `exportBcMatch({matchId, engineFingerprint, frames, actions})`：纯函数，按 `state_seq` 升序解码快照，喂给每个座位的 `DraftKnowledgeTracker`；在决策帧取 `seasons.view(state, seat, true)` 与该座位 `snapshot()`。
  - `matchHumanAction(candidates, human)`：先对双方做 `canonicalizeDecisionAction`（`organize-all` 每年内部 uid 升序，消除点击顺序差异；外层年份槽位仍按位置语义），再 `stableStringify` 精确匹配；再忽略 `paidSources`/`paidElements`/`discountedElements` 字段做第二遍匹配，记 `payment_only`；两遍都找不到时把人类动作追加到候选末尾，记 `forced=true`（仅用于 BC）。
  - `isDecisionAction`：跳过 `resign`/`undo`/`console*` 等记账动作。
- `src/training/replay-db.ts`：从生产 SQLite 库读 actions/frames。`createSqliteRunner(dbPath, {sudo})` spawn `sqlite3 -json`（默认 256MB buffer）；`listReplayMatchIds` 取同时有 actions 与 frames 的 seasons 对局（按 `created_at, id`）；`loadReplayMatch` 单局读 `select seq, seat, payload` 与 `select state_seq, hex(snapshot) as snap`，`matchId` 只允许 `[A-Za-z0-9_-]{1,64}`。
- `scripts/export-bc.ts` / `pnpm bc:export`：`--db /var/lib/bgx/bgx.db --sudo` 直接流式读库（每局两条 sqlite 查询，内存只留当前局），或旧的 `--dir <dumps>`；逐局写 JSONL 与 summary。
- `splitForMatch(matchId)`：`sha256(matchId)` 前 4 字节大端 `% 5 === 0` → `val`，否则 `train`。整局只进一个 split，随数据增长已有样本的归属不变。

## 输入格式

DB 模式（推荐，全量导出不需要在磁盘放 190MB hex 快照目录）：

```sql
select m.id as id from matches m
where m.game_id = 'seasons'
  and exists (select 1 from match_actions a where a.match_id = m.id)
  and exists (select 1 from match_replay_frames f where f.match_id = m.id)
order by m.created_at, m.id;
-- 每局：
select seq, seat, payload from match_actions where match_id = '<id>' order by seq;
select state_seq, hex(snapshot) as snap from match_replay_frames where match_id = '<id>' order by seq;
```

`--dir` 模式与 `scripts/audit-coverage.ts` 一致，由 DB 导出：

```sql
-- <match>.actions.json
select seq, seat, payload from match_actions where match_id = '<id>' order by seq;
-- <match>.frames.json
select state_seq, hex(snapshot) as snap from match_replay_frames where match_id = '<id>' order by seq;
```

`frames[].state_seq` 是「动作 seq − 该局最小动作 seq」；决策帧必须是动作**之前**的状态。`snap` 是序列化状态快照的 hex 编码 gzip。

```bash
# 从生产库全量导出（sudo 读 /var/lib/bgx/bgx.db）
npx tsx --tsconfig tsconfig.runtime.json scripts/export-bc.ts \
  --db /var/lib/bgx/bgx.db --sudo \
  --out data/bc/human-samples.jsonl [--limit N] [--match ID]

# 旧的本地 dumps 目录模式
npx tsx --tsconfig tsconfig.runtime.json scripts/export-bc.ts \
  --dir /tmp/cov-all --out data/bc/human-samples.jsonl [--limit N] [--match ID]
```

全量导出后建议 `gzip -c human-samples.jsonl > human-samples.jsonl.gz && rm human-samples.jsonl`（2026-12-18 全库 1.5GB → 136MB）；训练读取用 `.gz` 流即可。

## 样本（JSONL 一行一个）

```json
{
  "metadata": {
    "sampleVersion": 2,
    "generatorVersion": "candidates-v2",
    "engineFingerprint": "<engine.lock.json 的 distTreeSha256>",
    "matchId": "...", "seat": 0, "seq": 12,
    "split": "train|val", "playerCount": 2
  },
  "phase": "draft|organize|play",
  "view": { "...": "SeasonsGameView at decision, viewer seat = seat" },
  "draftInfo": {
    "seat": 0, "playerCount": 2,
    "knownOpponentPicks": [{ "seat": 1, "uid": 12, "round": 2 }],
    "knownDraftRemovals": [],
    "unknownFirstPicks": 1
  },
  "candidates": [{ "type": "draft-pick", "cardUid": 12 }],
  "humanAction": { "type": "draft-pick", "cardUid": 12 },
  "humanIndex": 0,
  "matchKind": "exact|payment_only|forced",
  "forced": false
}
```

- `view` 的 `isYou` 侧是该座位；`draftInfo` 由该座位从开局到该帧的 view 序列推导，只含公开可见信息。
- `candidates` 用 `generateCandidatesV2` 生成（最多 200），不含 `resign`/`undo`/`console*`。
- `forced=true` 的样本人类动作不在生成候选里；训练时应按契约保留（或仅用于 BC，不用于策略候选覆盖统计）。`<out>.summary.json` 给出逐局与汇总计数（`totals.bySplit`、`totals.byPlayerCount`，逐局带 `split`）。
- `split` 只用于 BC 训练/验证划分（设计稿 §8 的按 match 80/20），不要按样本随机切；`playerCount` 供只取 2 人局训练。

## 2026-12-18 全库导出

命令：`pnpm bc:export --db /var/lib/bgx/bgx.db --sudo --out data/bc/human-samples.jsonl`（`engineFingerprint=1ae98ed…091795`，246 局，2m01s）。

| 项 | 数量 |
|---|---|
| 可导出对局 | 246 |
| actions | 37,702 |
| samples | 36,797 |
| exact | 34,151（92.81%） |
| payment_only | 2,262（6.15%） |
| forced | 384（1.04%） |
| skippedNonDecision | 463 |
| skippedNoFrame | 442 |
| skippedBadPayload / skippedBadCandidates | 0 / 0 |
| byPhase | draft 4,429 / organize 914 / play 31,454 |
| bySplit | train 30,758 / val 6,039 |
| byPlayerCount | 2p 35,420 / 3p 361 / 4p 1,016 |

JSONL 1.5GB，gzip 后 136MB（`data/bc/human-samples.jsonl.gz`，gitignore）。`skippedNoFrame` 来自局内缺失快照的决策（`listReplayMatchIds` 只选有快照的局，但不保证每帧都有）；`skippedNonDecision` 为 resign/undo/console。

## 已知限制

- `organize-all` 全量有 1,680 种分配，候选 v2 只保留 beam 前 128（全局上限内实际 115 个）；91 条真实人类 `organize-all` 中 51 条 exact、40 条 forced。旧式 `organize` 与旧样本的 100% 覆盖保留。
- 损坏帧不会中断整局，但会让后续状态缺少该帧的轮抽观察，相关动作计 `skippedNoFrame`。
