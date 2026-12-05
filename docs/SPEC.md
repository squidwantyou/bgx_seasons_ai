# BGX 四季 AI（A3）技术选型、架构与开发规范

- 状态：已定稿，可开工
- 日期：2026-12-05
- 适用项目：`/home/squid/DSH_workspace/bgx-seasons-ai`
- 上游只读依赖：`/home/squid/DSH_workspace/boardgamex`、`/home/squid/DSH_workspace/bgx_seasons`
- 硬约束：**本阶段不修改 BGX / bgx_seasons 的任何源码**。只读它们的代码、协议和构建产物。

---

## 0. 一句话结论

本项目只做**四季（seasons）**，采用 **A3 混合架构**：

- **A2（进程内引擎）** 负责大批量自对弈、参数进化、回归测试；
- **A1（真协议 socket bot）** 负责真实房间验证、协议验收、线上展示；
- 两者共用同一套 **view-only 候选生成器 + 策略模块 + 参数快照**；
- 先做 **二人四季**，跑通 8 bots / 4 局并发；之后才考虑 16 bots、四人局。其他游戏不在本项目范围。

不引入 Python/OpenSpiel，不引入神经网络，不做浏览器自动化，不改 BGX 加 `legalActions`，不做在线学习。

---

## 1. 目标与非目标

### 1.1 目标

1. 在本机独立运行一个 BGX AI 训练与对局系统，不污染生产 BGX。
2. A2 能批量跑完整二人四季对局，动作合法率 ≥ 99.9%。
3. A1 能用真实账号、真实房间、真实 socket 完成对局，非法动作率 < 0.1%。
4. A1 与 A2 使用同一策略快照；在相同 view 下动作一致率 ≥ 99%。
5. 支持至少 8 个 bot / 4 局二人局并发，训练侧总内存 < 512MB。
6. 支持进化式自对弈：种群、变异、选择、hall of fame、固定种子验证。
7. 所有训练局使用 private 房、独立训练 server、独立 DB；生产 BGX 不受影响。
8. 规范可被新的 session 直接读取并开工。

### 1.2 非目标（本阶段明确不做）

- 不修改 `boardgamex` 或 `bgx_seasons` 的源码、schema、协议。
- 不给四季引擎加完整 `legalActions`。
- 不做四人局训练；四人局只保留 adapter 接口。
- 不做 LLM 决策、不做对话/人格。
- 不做神经网络、CFR、OpenSpiel 移植；后续研究另立项目。
- 不做 Playwright / 浏览器自动化。
- 不做在线学习；参数只在局间晋升。
- 不把训练局写进生产 DB；不在生产大厅创建 public 房。
- 不做自动匹配真人；不主动发聊天。

---

## 2. 关键决策与理由

| 决策 | 选择 | 理由 | 放弃的方案 |
|---|---|---|---|
| 运行形态 | 外部独立进程 | 与 BGX 解耦，BGX 升级不绑死；可独立限资源 | 内置 bot、改 BGX |
| 语言/运行时 | Node.js 22 + TypeScript ESM | 直接复用四季引擎与协议类型；A1 用 `socket.io-client` 同栈 | Python 重写引擎 |
| 训练主形态 | A2 进程内 | 无 socket/DB 开销，快、可复现、内存低 | 只跑 A1 |
| 验收形态 | A1 真协议 | 验证房间、重连、view 裁剪、actionId 幂等 | 只跑 A2 |
| 观察接口 | `engine.view(state, seat, true)` | 与服务器发给客户端的 view 同源；防止偷看 | 直接用完整 state |
| 候选生成 | view-only，共享模块 | A1/A2 才能同步参数和行为 | 服务端私有 state 生成 |
| 策略 v1 | 加权启发式 + 进化 | 无 GPU、可解释、CPU 可跑、易同步 | 神经网络、LLM |
| 搜索 | 暂不做前瞻搜索 | A1 无法本地模拟；做了也无法同步 | A2 单方面搜索 |
| 初始游戏 | 二人四季 | 零和、评估干净、2 人局支持成熟 | 四人四季、全游戏 |
| 初始规模 | 8 bots / 4 局 | 实测内存与资源安全 | 32/64 bots |
| 训练隔离 | 独立 server + DB + cgroup | 不污染生产、不抢事件循环 | 共用生产进程/DB |
| 引擎版本 | 锁 commit + 文件 hash | BGX 在开发，必须感知漂移 | 永远跟最新 |

### 2.1 为什么不是“A2 里做搜索，再把搜索结果给 A1”

A1 只有 view，没有权威 state，不能在本地可靠模拟对手和随机。若 A2 用完整 state 做搜索，A1 无法复现，参数/策略就不同步。  
因此 v1 的共享策略必须是**只依赖 view 的静态评估**。A2 可以用完整 state 做 fitness、调试、teacher/critic，但不能把“只有 A2 能算的东西”放进共享决策。

### 2.2 为什么不是“改 BGX 加 legalActions”

四季 `engine.ts` 约 7,116 行，11 种 `pendingChoice`，合法性散落在 `reduce` 各分支；完整穷举 legalActions 是 1–3 周起步且持续腐烂。  
现有 view 已经包含选择者需要的 `pendingChoice.options` 和手牌信息，足够生成候选；先用候选 + `reduce` 校验，不改上游。

---

## 3. 总体架构

```text
                    ┌─────────────────────────────┐
                    │  policy store (JSON)         │
                    │  current -> vN.json          │
                    └────────────┬────────────────┘
                                 │ load at game start
          ┌──────────────────────┴──────────────────────┐
          │                                             │
┌─────────▼──────────┐                       ┌──────────▼─────────┐
│ A2 in-process      │                       │ A1 socket arena    │
│ trainer/evaluator  │                       │ 8 bots / 4 rooms   │
│ engine.view/reduce │                       │ fetch + socket.io  │
└─────────┬──────────┘                       └──────────┬─────────┘
          │                                             │
          │ JSONL metrics / checkpoints                  │ private matches
          ▼                                             ▼
   /var/lib/bgx-seasons-ai/                             bgx-train :8791
   games/*.jsonl                                 DB /var/lib/bgx-train/bgx.db
```

### 3.1 进程模型

- **一个 `bgx-seasons-arena` 进程**管理 N 个 bot socket；不要一 bot 一进程。
- A2 训练器可以在同一进程内用 `worker_threads` 跑并行批次；worker 数 ≤ `min(3, cpus-1)`。
- A1 和 A2 可以同时跑，但共用 `bgx-train.slice` 的 cgroup 上限。
- 训练 server 是独立 `bgx-train.service`，与生产 `bgx.service` 完全分开。

### 3.2 数据流

1. 训练器生成/选择 genome（参数）。
2. A2 用 genome 跑对局，输出胜负、得分、非法率、动作统计。
3. 进化器更新种群，产出 champion。
4. 晋升脚本做验证：固定种子、对 baseline、A1 canary。
5. 通过后写 `policies/current`。
6. A1 arena 在下一局开始时加载新快照。
7. A1 的真实对局日志回传，作为 canary/回归数据，不参与在线更新。

---

## 4. 仓库与模块

```text
bgx-seasons-ai/
  package.json
  pnpm-lock.yaml
  tsconfig.json
  vitest.config.ts
  README.md
  docs/
    SPEC.md                 # 本文件
    WORKLOG.md              # 追加式工作日志
    DECISIONS.md            # 可选：后续架构决策记录
  src/
    config.ts               # env 解析、路径、校验
    logger.ts               # 结构化日志
    rng.ts                  # 可复现 RNG
    errors.ts               # 错误类型
    types.ts                # 共享类型
    policy/
      types.ts              # Policy / Decision / Context
      params.ts             # 参数 schema、默认值、校验
      seasons2p.ts          # v1 加权启发式
      registry.ts           # policy id -> implementation
    games/
      seasons/
        view.ts             # view 类型守卫/归一化
        actor.ts            # 当前该谁行动
        candidates.ts       # view-only 候选生成
        actions.ts          # 动作构造/去重/排序
        evaluate.ts         # 终局分数/特征
        catalog.ts          # 公开卡牌静态数据访问
    runners/
      inproc.ts             # A2 主循环
      accounts.ts           # 注册/登录/cookie jar
      room.ts               # 建房/加入/开局/重连
      socket.ts             # A1 socket 循环
      gating.ts             # canAct / 去重 / 重试
    trainer/
      genome.ts             # 参数编码
      evolve.ts             # 种群、选择、变异
      evaluate.ts           # 对局评估
      elo.ts                # Elo/胜率
      checkpoint.ts         # 保存/加载
      halloffame.ts         # 基线池
    contract/
      engine-lock.ts        # 引擎 hash 校验
      view-fixtures/        # 固定 view 样本
      parity.test.ts        # A1/A2 一致性
    metrics/
      jsonl.ts              # 追加写、rotate
      aggregate.ts          # 汇总
  scripts/
    a2.ts                   # CLI: 跑 N 局
    a1.ts                   # CLI: 跑房间
    evolve.ts               # CLI: 进化
    promote.ts              # CLI: 晋升参数
    check-engine.ts         # CLI: 校验引擎
    bench.ts                # CLI: 性能
  test/
    candidates.test.ts
    policy.test.ts
    determinism.test.ts
    actor.test.ts
    engine-lock.test.ts
    integration-a2.test.ts
```

### 4.1 模块边界

- `games/seasons/*` 只能 import：
  - `@bgx/seasons` 的公开导出（`server` / `protocol` / 卡牌公开数据）；
  - 本仓库的 `policy/types`、`rng`、`errors`。
- `policy/*` 不得 import `runners/*`，不得访问 socket、DB、文件系统。
- `runners/inproc` 不得 import `runners/socket`；反之亦然。共享逻辑放 `policy`/`games`。
- `trainer/*` 可以 import A2，不得 import A1 的网络实现。
- 任何模块不得 import `boardgamex/apps/server/src/*` 的内部文件；只用公开协议包/引擎包。

### 4.2 依赖

运行时：

- `@bgx/seasons`（`link:` 到 `/home/squid/DSH_workspace/bgx_seasons`）
- `@bgx/protocol`（`link:` 到 `/home/squid/DSH_workspace/boardgamex/packages/protocol`）
- `@bgx/game-kit`（`link:` 到 `/home/squid/DSH_workspace/boardgamex/packages/game-kit`）
- `socket.io-client`
- `zod`（边界校验；版本与上游兼容）
- `pino` 或自写轻量 logger（推荐自写，减少依赖）

开发：

- `typescript`、`tsx`、`vitest`、`@types/node`
- 可选 `prettier`；不强制 ESLint，`tsc --noEmit` + 测试是硬门槛

禁止：

- Playwright、Puppeteer
- 大型 ML 框架（先不引入）
- 任何会修改上游源码的 postinstall

---

## 5. A2：进程内引擎 runner

### 5.1 引擎加载

```ts
import { seasons } from '@bgx/seasons/server/engine';
import { CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import { createRng } from '@bgx/game-kit/random';
```

要求：

- 使用 `dist` 构建产物，不用 `tsx` 直接跑源码；避免与生产编译差异。
- 启动时校验 `engine.lock.json`（见 10.3）。
- 只使用公开导出；不 import 引擎内部函数。
- `CARD_BY_ID` 只用于公开卡牌静态数据；不得用来读取隐藏信息。

### 5.2 主循环

```ts
let state = seasons.setup(2, options, createRng(seed));
let seq = 0;

while (!seasons.finished(state)) {
  const actor = actorOf(state);              // 见 5.3
  if (actor === null) throw new Error('no_actor');

  const view = seasons.view(state, actor, true);
  const candidates = generateCandidates(view, actor);
  if (candidates.length === 0) throw new NoLegalCandidate(view);

  const decision = policy.decide(view, candidates, {
    seat: actor,
    rng: createRng(`${seed}:policy:${seq}`),
    params,
  });

  const nextSeq = seq + 1;
  const result = seasons.reduce(state, actor, decision.action, {
    now: 0,                                   // 四季不依赖真实时间；固定值保证可复现
    rng: createRng(`${seed}:${nextSeq}`),      // 与服务端一致：seed + ":" + 第 n 个动作
  });
  if (!result.ok) throw new IllegalAction(result.code, result.message, decision.action);

  state = result.state;
  seq += 1;
}
```

必须遵守：

- `setup` 用 `createRng(seed)`。
- `reduce` 用 `createRng(seed + ":" + nextSeq)`，其中 `nextSeq = seq + 1`，与 `matches.ts:503` 的 `seed:nextSeq` 派生一致。
- `now` 用固定 `0`（四季不依赖真实时间）；不要用 `Date.now()`，否则不可复现。
- 每步只允许一个动作；动作失败即抛错，不静默重试。
- 单局 guard：`seq <= 20000`；超时/超步数记 `engine_loop_guard`。
- 终局后读 `state.result` / `seasons.rankings(state)`；不要自己算名次。

### 5.3 actor 判定（四季）

四季不是简单的 `turn()` 循环，必须按阶段判定：

```ts
function actorOf(state): number | null {
  if (state.phase === 'ended') return null;
  if (state.pendingChoice) return state.pendingChoice.choosingSeat;

  if (state.phase === 'draft') {
    const p = state.players.find(p => p.drafted.length === state.draftRound);
    return p ? p.seat : null;
  }
  if (state.phase === 'organize') {
    const p = state.players.find(p => !p.organizeDone);
    return p ? p.seat : null;
  }
  if (state.turnOwner === null) return state.currentPicker; // 选骰
  return state.turnOwner;
}
```

注意：

- `pendingChoice` 优先于一切；选择者可能不是 `turnOwner`。
- `draft` 阶段 `turn()` 返回 null，不能用 `turn()` 当唯一入口。
- `organize` 阶段同理。
- 选骰阶段 `currentPicker` 才是行动者。
- 若 `actorOf` 返回 null 但未结束，视为引擎状态异常，直接失败并记录 state 摘要。

### 5.4 观测：只用 view

- 每步调用 `seasons.view(state, actor, true)`。
- `view.players[seat].isYou` 必须为 true；`view.myTurn` 只作为辅助，不单独依赖。
- 策略不得接收 `state`、`state.players[*].hand`、`state.deck`、`state.pendingCards` 等权威字段。
- A2 可以用 `state` 做：
  - 终局分数/fitness；
  - 调试日志；
  - teacher/critic 离线分析；
  - 但不能进入 `policy.decide` 的输入。
- 代码层强制：`decide(view, candidates, ctx)` 的签名只有 view；TypeScript 不传 state。

### 5.5 并行

- 单进程顺序跑是基线；需要吞吐时用 `worker_threads`。
- 每个 worker 独立 import 引擎、独立 RNG；不共享可变 state。
- worker 数默认 `min(3, os.cpus().length - 1)`；4 核机器最多 3。
- 每个 worker 一次跑一批（如 50 局），主进程汇总；不要一局一 worker。
- 每 worker RSS 目标 < 150MB；总训练进程 < 400MB。
- 结果通过 `postMessage` 回传精简 JSON，不要回传完整 state。

---

## 6. A1：真协议 socket runner

### 6.1 账号

- 8 个专用账号，用户名 `bgx_ai_01` … `bgx_ai_08`，昵称明确标注 AI。
- 首次运行：`POST /api/auth/register`；已存在则 `POST /api/auth/login`。
- Cookie 名 `bgx_sid`；每个账号独立 cookie jar，文件权限 `600`。
- 启动时用 `GET /api/me` 验证会话；401 则重新 login。
- 账号文件 `BGX_ACCOUNTS_FILE`，格式：

```json
[
  { "username": "bgx_ai_01", "password": "…", "name": "BGX-AI-01" }
]
```

- 账号文件、cookie 目录不得进 git。
- 不用游客账号做长期训练；游客无法稳定恢复。

### 6.2 房间生命周期

每局：

1. host bot：`POST /api/matches`
   ```json
   { "gameId": "seasons", "visibility": "private", "options": {} }
   ```
2. guest bot：`POST /api/matches/:id/join`
3. host bot：`POST /api/matches/:id/start`
4. 两个 bot 连接 socket，发送 `join {t:'join',matchId}`，收 `snapshot`。
5. 对局结束后记录结果。
6. 下一局重新建房；不要复用未清理的 active 房。

约束：

- 只有 waiting 且未满可 join；`start` 只有房主可调用。
- 二人四季 `minPlayers=2`；两人都入座后 start。
- private 房不会出现在大厅；仍要避免在生产 server 上跑。
- 如果 start 失败：leave/abort，记录，换房。
- 如果对局卡住：host `POST /api/matches/:id/abort`；guest leave；记录 `stuck`。
- 可选 rematch，但 v1 优先“每局新建”，减少状态污染。

### 6.3 Socket 协议

连接：

```ts
io(BGX_URL, {
  path: '/socket.io',
  transports: ['websocket'],
  extraHeaders: { Cookie: `bgx_sid=${sid}` },
  reconnection: true,
  reconnectionAttempts: 10,
  reconnectionDelayMax: 5000,
});
```

发送：

```ts
socket.emit('join', { t: 'join', matchId });
socket.emit('action', {
  t: 'action',
  matchId,
  actionId,
  action,
});
```

接收：

- `snapshot { t:'snapshot', view }`
- `update { t:'update', view, events }`
- `error { t:'error', code, message, actionId? }`
- `rematch { t:'rematch', matchId }`

规则：

- 一个 socket 同一时间只 join 一个房；换房先 `leave`。
- `buildView` 按 socket 的 userId 投影；不要用别人的 view。
- `actionId` 长度 1–64；用 `randomUUID()` 或 `${matchId}:${seat}:${version}:${seq}`。
- 重发同一动作必须复用同一 `actionId`；服务端幂等。
- 新动作必须用新 `actionId`。
- 不要在 `waiting`/`finished` 发动作。
- 不要发 `chat`；不要发 `console-*`/`undo` 作弊动作。

### 6.4 行动门控

在收到 `snapshot`/`update` 后：

```ts
function canAct(view: MatchView, seat: number): boolean {
  if (view.status !== 'active') return false;
  if (!view.game) return false;
  const g = view.game as SeasonsGameView;

  if (g.pendingChoice) return g.pendingChoice.choosingSeat === seat;
  if (g.myTurn) return true;
  return false;
}
```

更稳妥的显式判定（与 A2 的 `actorOf` 对齐）：

```ts
if (g.pendingChoice) return g.pendingChoice.choosingSeat === seat;
if (g.phase === 'draft') return !g.draftPickedThisRound.includes(seat);
if (g.phase === 'organize') return !g.players[seat].organizeDone;
if (g.phase === 'play' && g.turnOwner === null) return g.currentPicker === seat;
return g.turnOwner === seat;
```

必须做：

- 去重：同一 `view.version` 只决策一次。
- 动作队列：同一时刻最多一个 in-flight action。
- 超时：`BGX_ACTION_TIMEOUT_MS`（默认 5000）；超时先重发同 `actionId` 一次，再失败。
- `bad_action`：从候选里移除该动作，最多重试 3 个候选；仍失败则 abort/记录。
- `not_your_turn` / `match_not_started` / `match_finished`：不要重试，重新等 update 或结束。
- `not_in_match`：重新 `join`。
- 连续 3 次非法动作：离开房间、标记该 genome 有问题、告警。

### 6.5 重连

- `disconnect` 后 socket.io 自动重连；重连成功必须重新 `join`。
- 重连后以 `snapshot` 为准，丢弃旧 view。
- 若断线超过 30s：尝试 abort（如果是 host）或 leave；记录 `disconnect_timeout`。
- 服务端没有回合倒计时；对方掉线会永久等待，所以 runner 必须有 watchdog。

### 6.6 并发

- 8 bots = 4 个房间；一个进程内维护 4 个 `RoomSession`。
- 每个 RoomSession：host/guest 账号、socket、matchId、seat、in-flight action、lastVersion。
- 房间 pair 轮换，避免固定搭档过拟合。
- 任何一房异常不影响其他房；异常房重建。
- 连接数上限：8；不要一个账号多开 socket 进同一房。

---

## 7. 共享策略与候选生成

### 7.1 接口

```ts
export interface DecisionContext {
  seat: number;
  rng: Rng;
  params: SeasonsParams;
  policyId: string;
}

export interface PolicyDecision {
  action: SeasonsAction;
  candidateIndex: number;
  score: number;
  reason?: string;
}

export interface SeasonsPolicy {
  readonly id: string;
  decide(
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): PolicyDecision;
}

export interface CandidateGenerator {
  generate(view: SeasonsGameView, seat: number): SeasonsAction[];
}
```

要求：

- `decide` 必须返回 `candidates` 中的一个（引用或深相等）。
- 候选为空 -> 抛 `NoLegalCandidate`；不得随机造动作。
- `decide` 不得访问 `state`、网络、文件、时间。
- 同 view + 同 params + 同 rng seed -> 同 decision。
- 候选顺序必须稳定：按 `type`、`cardUid`、`dieIndex`、`choice` 的稳定序列化排序；不用 `Set` 直接迭代。

### 7.2 候选生成：普通动作

按阶段生成：

**draft**

- `draft-pick`：`view.players[seat].draftHand` 中每张牌一个候选。

**organize**

- `organize`：第一次从 `drafted` 中选 3 张作为第 1 年；第二次从 `organizeRemaining` 中选 3 张作为第 2 年（第 3 年由引擎自动取剩余牌）。组合数大时限制（见 7.4）。
- `organize-reset`：可选；默认不生成，除非没有合法组合。

**选骰**

- `draft-dice`：`view.dice` 中 `pickedBy === null` 的每个 index。

**行动阶段**

- `summon`：手牌每张一个基础候选（不传 `paidSources`，让引擎从 reserve 自动支付）。
- `summon` 变体：仅当基础候选失败/需要卡上能量时，生成 `paidSources` 变体（见 7.3）。
- `summon-otus`：若 `view.otusOffer`（或 `view.otusPool`）非空且可召唤；只对当前行动者可见。
- `activate`：`view.players[seat].played` 中每张有可用 ability 的牌；`abilityKey` 从 view 的公开 ability 信息取。
- `transmute` / `transmute-batch`：按 `view.transmuteValues` 和当前能量生成；v1 可只生成单元素 transmute。
- `use-badge`：`badgeType` 1–4，按 view 的 `badgesUsed`/`badgeDraw` 生成；不确定时宁可不生成。
- `badge-keep`：当 `view.players[seat].badgeDraw` 有 2 张时，为每张生成 `{type:'badge-keep',cardUid}`。
- `steadfast`：当 view 显示需要时，生成 `gauge|energy|transmute|skip`。
- `end-turn`：始终最后生成，作为兜底。
- `resign`：训练默认不生成；正式展示可在必败时启用。
- `undo`、`console-*`：**永不生成**。

**pendingChoice（11 种）**

以引擎 `resolveChoice` 的 switch 为准；v1 至少覆盖：

| kind | 候选 shape（放进 `{type:'resolve-choice', choice}`） |
|---|---|
| `element_alloc` | 元素分配对象；按 `options` 的数量/上限生成 |
| `card_pick` | `{ uid }` |
| `card_list` | `[uid, ...]` 或按 `options.keep` 的数组 |
| `multi_player_pick` | `{ uid }` |
| `month_advance` | `{ direction, steps }` |
| `element_pick` | `{ element }` |
| `element_multi` | `[element, ...]` |
| `sacrifice_cards` | `uid` |
| `branch` | `{ id }` |
| `energy_discard` | `{ water, air, fire, earth }` |
| `energy_swap` | `{ discard: { water, air, fire, earth } }` |

注意：

- 形状是 `unknown`，必须以引擎实际接受为准；每个 kind 至少一个 golden test。
- `options.cards` 只对选择者可见；view 已按 `choosingSeat` 裁剪，直接用。
- `speedwall` 的 `card` 被隐藏；不要尝试猜。
- 未知 kind：抛 `UnknownChoiceKind`，**不要**回退随机；A1 应 abort 并告警。

### 7.3 支付来源（paidSources）

`summon`/`activate`/`transmute` 的 `paidSources` 是最容易非法的地方。

v1 策略：

1. 先发不带 `paidSources` 的候选，让引擎从 reserve 自动支付。
2. 若失败且 view 显示卡上有 `stored` 能量，生成“reserve 优先、卡牌补足”的变体。
3. `elementSourceSchema`：`{ element, source:'reserve'|'card', cardUid?, slot? }`。
4. 每个元素最多一个来源；总来源数 ≤20（schema 上限）。
5. 生成顺序稳定：reserve 在前，卡牌按 `cardUid` 升序。
6. 不做全组合穷举；每张牌最多 2–3 个支付变体。
7. 所有变体在 A2 用 `reduce` 验证；A1 只发已验证形状。

### 7.4 候选数量上限

- 单次决策候选 ≤ 200。
- `organize` 组合：第一次从 `drafted`、第二次从 `organizeRemaining` 选 3；若 `C(n,3) > 200`，按启发式预筛（牌面分/费用/季节）取前 200。
- `summon`：每张手牌 1 个基础 + 最多 2 个支付变体。
- `pendingChoice`：按 options 数量；`element_alloc` 用贪心分配 + 少量变体，不穷举。
- 超过上限时记录 `candidates_truncated`，不要静默丢弃。

### 7.5 v1 策略：加权启发式

特征（全部来自 view + 公开卡牌数据）：

- 卡牌分/效果分；
- 水晶增减；
- 能量产出/消耗；
- 召唤等级/gauge；
- 手牌数量/牌差；
- 季节/月份剩余价值；
- badge 使用；
- 风险（需要弃牌/牺牲/锁定）；
- tempo（本回合结束前还能做什么）。

决策：

```text
score(candidate) = Σ weight_i * feature_i(candidate, view)
```

- 先按 score 降序；同分用 `ctx.rng` 的确定性 tie-break（seed 来自 `matchSeed:seq`）。
- 参数是 `weights` + 少量阈值；初始值手工给。
- 不做 one-ply 搜索（A1 无法复现）。
- v1 目标：对随机合法策略胜率 ≥ 90%，对贪心 baseline ≥ 60%（先测再调）。

### 7.6 参数 schema

```json
{
  "schema": 1,
  "game": "seasons",
  "players": 2,
  "policy": "heuristic-v1",
  "engine": {
    "package": "@bgx/seasons",
    "version": "0.1.0",
    "commit": "<git sha>",
    "engineSha256": "<sha256>"
  },
  "params": {
    "weights": {
      "cardPoints": 1.0,
      "crystal": 0.8,
      "energy": 0.6,
      "gauge": 0.5,
      "hand": 0.4,
      "tempo": 0.7,
      "badge": 0.3,
      "risk": -0.6
    },
    "thresholds": {
      "minSummonScore": 0.0,
      "endTurnBias": 0.0
    }
  },
  "createdAt": "2026-12-05T16:40:00Z",
  "metrics": {
    "trainWinRate": 0.0,
    "validationWinRate": 0.0
  }
}
```

要求：

- `schema` 变更必须升版本；旧参数不能静默读。
- 参数文件不可变；晋升用新文件 + `current` 指向。
- 加载时校验 `engine` hash；不匹配拒绝启动。
- 参数里不能有函数、正则、路径、环境变量。

### 7.7 A1/A2 同步

- 同一 `policy` 模块、同一 `CandidateGenerator`、同一参数文件。
- A1 在每局开始前加载 `current`；A2 在每批开始前加载。
- 每局日志记录 `policyId`、参数文件 hash、引擎 hash。
- 晋升脚本必须跑 parity；不通过不切换 `current`。
- 不在局中 reload；不共享可变对象。

---

## 8. 训练与进化

### 8.1 基因组

- genome = 参数 JSON（权重/阈值）。
- 初始种群：手工 baseline + 在其附近高斯扰动（σ=0.1–0.3）。
- 种群 K=16–24；v1 从 16 开始。
- 每个 genome 有稳定 `id`（内容 hash 前 12 位）。

### 8.2 评估

- 2 人局，双方可以是：
  - genome vs baseline（随机合法 / 贪心 / 旧 champion）；
  - genome vs genome（自对弈，用于多样性）。
- 每评估单元：固定种子集合，座位轮换（先手/后手各半）。
- 每 genome 每代至少 100 局；验证集单独 100 局。
- 指标：胜率、平均分差、非法率、超时率、平均步数。
- fitness：

```text
fitness = winRate
        + 0.25 * normalizedScoreMargin
        - 5.0 * illegalRate
        - 2.0 * timeoutRate
```

- 置信区间：Wilson interval；胜率差小于 5% 不宣称更强。

### 8.3 选择/变异

- 精英保留：前 10%。
- 锦标赛选择：size 3。
- 交叉：均匀交叉，概率 0.5。
- 变异：每个权重以 0.1 概率加高斯噪声（σ=0.05–0.2）；阈值同理。
- 移民：每代注入 1–2 个随机 genome，防早熟。
- Hall of fame：保留最近 8 个 champion + 2 个 baseline；评估必须包含。
- 停止：20 代，或连续 5 代验证集无提升。

### 8.4 种子与防过拟合

- 训练种子：`1..100000`；验证种子：`200000..299999`；测试种子：`300000..`。
- 固定种子集合写入配置，不随机抽。
- 每次评估记录种子；可复现。
- 同一 genome 不在验证种子上训练。
- 防止“骰子好”：每局种子独立；报告均值 + 置信区间。
- 先手优势：座位轮换；报告先手/后手胜率。

### 8.5 检查点

- 每代保存：`checkpoints/gen-0007/`，含 population、metrics、hallOfFame、config。
- 只保留最近 5 代 + 最佳代；旧代可归档。
- 断点续跑：`--resume checkpoints/gen-0007`。
- 失败可重放：固定种子 + genome + engine hash。

### 8.6 A1 验证

- 每个 champion 晋升前：
  - A2 固定验证集 ≥ 200 局；
  - A1 真实房间 ≥ 10 局（private）；
  - 非法率 0；
  - parity ≥ 99%；
  - 对当前 champion 胜率不低于 45%（避免退化）。
- 通过后写 `current`；否则保留旧 champion 并记录。

---

## 9. 基础设施与隔离

### 9.1 目录/端口

| 项 | 值 |
|---|---|
| 训练 server | `127.0.0.1:8791` |
| 训练 DB | `/var/lib/bgx-train/bgx.db` |
| 训练代码 | `/opt/bgx/app`（只读复用生产构建） |
| Arena 代码 | `/opt/bgx-seasons-ai` |
| 参数/检查点 | `/var/lib/bgx-seasons-ai/` |
| 日志 | journald + `/var/lib/bgx-seasons-ai/logs/` |
| 账号/cookie | `/var/lib/bgx-seasons-ai/accounts/`（600） |
| cgroup | `bgx-train.slice` |

### 9.2 训练 server 环境

```ini
NODE_ENV=production
PORT=8791
HOST=127.0.0.1
DB_PATH=/var/lib/bgx-train/bgx.db
PUBLIC_BASE_PATH=/
COOKIE_SECURE=0
```

- 直连：REST `http://127.0.0.1:8791/api/...`；Socket.IO `path: '/socket.io'`。
- 不加反向代理；`PUBLIC_BASE_PATH` 只影响 cookie Path。
- 不与生产共用 DB；不与生产共用端口。
- 不运行 `pnpm build` 到 `/opt/bgx/app`；只读。

### 9.3 cgroup

`/etc/systemd/system/bgx-train.slice`：

```ini
[Slice]
MemoryHigh=384M
MemoryMax=512M
MemorySwapMax=0
CPUQuota=200%
IOWeight=50
TasksMax=512
```

- 8 bots / 4 局：512MB 足够。
- 16 bots：可提到 768MB，但只在生产空闲时跑。
- 24+：不在本机跑。
- `MemorySwapMax=0`：训练超限被 cgroup 杀，不拖垮 swap。
- `OOMScoreAdjust=500`：训练 unit 更容易被选中。

### 9.4 systemd

`/etc/systemd/system/bgx-train.service`：

```ini
[Unit]
Description=BGX training server
After=network.target

[Service]
Type=simple
User=bgx
Group=bgx
WorkingDirectory=/opt/bgx/app
Environment=NODE_ENV=production
Environment=PORT=8791
Environment=HOST=127.0.0.1
Environment=DB_PATH=/var/lib/bgx-train/bgx.db
Environment=PUBLIC_BASE_PATH=/
Environment=COOKIE_SECURE=0
ExecStart=/usr/local/bin/node apps/server/dist/index.js
Restart=on-failure
RestartSec=2
TimeoutStopSec=10
Slice=bgx-train.slice
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/var/lib/bgx-train
LimitNOFILE=65535
OOMScoreAdjust=500
```

`/etc/systemd/system/bgx-seasons-arena.service`：

```ini
[Unit]
Description=BGX AI arena
After=bgx-train.service
Wants=bgx-train.service

[Service]
Type=simple
User=bgx
Group=bgx
WorkingDirectory=/opt/bgx-seasons-ai
EnvironmentFile=/etc/bgx-seasons-ai/arena.env
ExecStart=/usr/local/bin/node dist/scripts/a1.js
Restart=on-failure
RestartSec=5
TimeoutStopSec=15
Slice=bgx-train.slice
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/var/lib/bgx-seasons-ai
LimitNOFILE=65535
OOMScoreAdjust=500
```

- `/etc/bgx-seasons-ai/arena.env` 权限 600；不提交。
- `/var/lib/bgx-seasons-ai` 归 `bgx`，750。
- 部署 arena 代码到 `/opt/bgx-seasons-ai`，不要从 `/home` 直接跑 systemd（`ProtectHome=true`）。

### 9.5 资源预算

| 规模 | bot 进程 | server 增量 | 总增量 | 判断 |
|---|---:|---:|---:|---|
| 4 bots / 2 局 | 70–90MB | 40–60MB | 110–150MB | 轻松 |
| 8 bots / 4 局 | 90–130MB | 50–80MB | 140–210MB | 推荐 |
| 16 bots / 8 局 | 140–200MB | 70–120MB | 210–320MB | 上限 |
| 24 bots / 12 局 | 180–260MB | 90–150MB | 270–410MB | 独立实例才考虑 |
| 32 bots / 16 局 | 220–320MB | 110–180MB | 330–500MB | 不推荐本机 |

- 生产 `bgx.service` 当前 RSS ~35MB，cgroup 1G。
- 机器 4 核 / 3723MB；available 约 1.1GB；swap 已用约 1.5GB。
- 训练后如果 available < 300MB，暂停 arena，只保留 server。

### 9.6 DB 保留

训练库可随时清空；建议保留 7 天：

```sql
DELETE FROM matches
WHERE ended_at IS NOT NULL
  AND ended_at < (strftime('%s','now') - 7*86400) * 1000;
```

- `matches` 对 seats/events/actions/rankings/replay/chat 有 `ON DELETE CASCADE`，且 `PRAGMA foreign_keys=ON`。
- 删除后低峰期 `PRAGMA wal_checkpoint(TRUNCATE);`，再考虑 `VACUUM;`。
- 训练库上限 1–2GB；超过暂停 arena，清理后再开。
- 不要在生产库执行；不要共用 `DB_PATH`。

### 9.7 代码隔离

- 训练 server 复用 `/opt/bgx/app` 只读；只改环境变量。
- 不修改 `/opt/bgx/app` 源码；不 `pnpm build` 到该目录。
- 如果需要改 BGX 服务端做实验，另建 `/opt/bgx-train/app` 或 git worktree，不碰生产目录。
- `bgx_seasons` 只构建 `dist`；记录 commit + hash；不改源码。

---

## 10. 版本与契约

### 10.1 为什么需要锁

BGX 在开发中：游戏规则、view 字段、动作 schema 都可能变。A2 直接 import 引擎，A1 走线上协议；两者都可能悄悄漂移。  
必须把“当前适配的引擎版本”变成显式契约。

### 10.2 `engine.lock.json`

```json
{
  "game": "seasons",
  "package": "@bgx/seasons",
  "version": "0.1.0",
  "commit": "<bgx_seasons git sha>",
  "engineSha256": "<sha256 of dist/server/engine.js>",
  "protocolSha256": "<sha256 of dist/protocol/seasons.js>",
  "catalogHash": "<sha256 of GET /api/games JSON>",
  "checkedAt": "2026-12-05T16:40:00Z"
}
```

启动时：

1. `check-engine` 计算本地 dist hash，与 lock 比较；不匹配 -> 拒绝启动 A2/A1。
2. A1 额外请求 `GET /api/games`，对 `games` JSON 做规范化 hash；不匹配 -> 告警/停止。
3. 更新引擎必须显式改 lock，并跑全量 contract/golden 测试；不允许“自动跟随最新”。

### 10.3 契约测试

- 每个 `pendingChoice.kind` 至少一个固定 state/view fixture，断言：
  - 候选生成非空；
  - 每个候选 `seasons.reduce` 成功；
  - 策略选择在候选内。
- 每个普通动作类型至少一个 fixture。
- 固定 view 的 golden 文件；字段缺失/新增要显式更新。
- A1/A2 parity：同一 view、同一参数，候选集合与最终动作一致。
- 引擎 hash 不匹配时测试必须失败，不能 skip。

### 10.4 失败策略

- 未知游戏 -> 不加入，记录 `unsupported_game`。
- 未知 `pendingChoice.kind` -> `UnknownChoiceKind`，abort/告警，不随机。
- view 缺关键字段 -> `ViewSchemaError`，abort。
- 连续 3 次 `bad_action` -> 离开房间，标记 genome 异常。
- 引擎 hash 不匹配 -> 整个 runner 停止，等待人工升级。
- 训练 server 不可用 -> A1 退避重连；超过 5 分钟停止并告警。

---

## 11. 开发规范

### 11.1 语言/风格

- Node.js 22，TypeScript strict，ESM（`"type": "module"`）。
- `tsconfig` 至少：
  ```json
  {
    "strict": true,
    "noUncheckedIndexedAccess": true,
    "exactOptionalPropertyTypes": true,
    "noImplicitOverride": true,
    "noFallthroughCasesInSwitch": true,
    "module": "NodeNext",
    "moduleResolution": "NodeNext",
    "target": "ES2022"
  }
  ```
- 禁止 `any`；边界用 `unknown` + zod/类型守卫。
- 对外函数显式返回类型；内部可推断。
- 模块 < 400 行；超过就拆。
- 不用 `enum`（用 union/const object）；不用 `namespace`。
- 不写 `console.log` 到库代码；用 `logger`。
- 不吞异常；要么处理，要么带上下文抛出。

### 11.2 确定性

- 禁止在 `policy`/`candidates` 中使用：
  - `Math.random`
  - `Date.now` / `new Date`
  - `crypto.randomUUID`（决策路径）
  - 全局可变状态
- 随机只来自 `ctx.rng`。
- 排序必须显式、稳定；不依赖对象 key 顺序/Set 迭代。
- 浮点评分允许，但 tie-break 必须确定。
- 所有对局记录 seed；可重放。

### 11.3 错误类型

```ts
class BgxAiError extends Error { code: string; details?: unknown }
class NoLegalCandidate extends BgxAiError {}
class IllegalAction extends BgxAiError {}
class UnknownChoiceKind extends BgxAiError {}
class ViewSchemaError extends BgxAiError {}
class EngineDrift extends BgxAiError {}
class ProtocolError extends BgxAiError {}
class ResourceLimit extends BgxAiError {}
```

- `code` 稳定、可检索；日志带 `matchId`/`seat`/`policyId`。
- 用户可见错误不泄露 cookie/token。

### 11.4 日志

结构化 JSON Lines，字段至少：

```json
{
  "ts": "2026-12-05T16:40:00.000Z",
  "level": "info",
  "event": "game_end",
  "mode": "a2",
  "game": "seasons",
  "players": 2,
  "matchId": "…",
  "seed": 12345,
  "policyId": "heuristic-v1:ab12cd34",
  "engineSha256": "…",
  "turns": 142,
  "result": { "winner": 0, "scores": [210, 180] },
  "illegal": 0,
  "durationMs": 850
}
```

- 每次决策可 debug 记录候选数/选择/分数；生产默认 info。
- 不记录完整 cookie、密码、对手隐藏手牌。
- 日志按天 rotate；保留 30 天。

### 11.5 测试

硬门槛：

- `pnpm typecheck` 通过。
- `pnpm test` 通过。
- 新增候选类型/策略特征必须带测试。
- 任何 `pendingChoice` 改动必须更新 golden。
- A1 相关改动必须跑本地 integration（至少 1 局）。
- 不允许 `test.skip` 掩盖引擎漂移；可以标记 `quarantine` 但必须告警。

测试层级：

1. 单元：RNG、actor、候选去重/排序、参数校验。
2. 属性：随机 view fixture 上所有候选 `reduce` 成功；策略总在候选内。
3. Golden：固定 view -> 固定候选/动作。
4. 集成 A2：1000 局无崩溃，非法率阈值。
5. 集成 A1：本地 2 bots 完成 1 局；重连 1 次。
6. Parity：固定 view 上 A1/A2 一致。
7. 性能：1000 局耗时、RSS、决策 p95。
8. 资源：8 bots 24h soak（手动/夜间）。

### 11.6 Git / 工作日志

- 分支：`main` 稳定；功能分支 `feat/...`。
- Commit：`feat(seasons): ...`、`fix(a1): ...`、`test: ...`、`docs: ...`。
- 每个 PR/合并前：typecheck + test + 相关 benchmark。
- 每次工作追加 `docs/WORKLOG.md`：
  ```text
  - 2026-12-05 16:40 · 做了什么 · 为什么 · 结果/提交
  ```
- 不把 `node_modules`、DB、cookie、账号、日志提交。
- 参数快照可以提交小 JSON；大 checkpoint 不进 git。

### 11.7 安全

- 账号密码只在 `arena.env`/accounts 文件，权限 600。
- 不在日志/错误里输出密码、cookie、完整 Set-Cookie。
- 不主动发 chat；不骚扰真人。
- 不连接生产 DB；不读取生产 session。
- 训练 server 只绑 `127.0.0.1`。
- 如用浏览器看训练服，绑 `127.0.0.2` 或不同主机名，避免 `bgx_sid` cookie 串。

### 11.8 依赖升级

- 升级 `@bgx/seasons`/BGX 协议 = 引擎变更：必须改 lock + 全量 contract + parity + A1 canary。
- 升级 `socket.io-client` 等：跑 A1 integration 1 局。
- 不自动升级；`pnpm update` 后必须提交 lock 和测试结果。

---

## 12. 路线图

估算按“熟悉代码后、单人、专注”计算；新 session 可按阶段推进。

### P0 脚手架（0.5–1 天）

交付：

- `bgx-seasons-ai` 仓库、`package.json`、tsconfig、vitest、logger、config、RNG、错误类型。
- `engine.lock.json` + `check-engine`。
- `README` 快速开始。
- 成功 import `seasons`，跑 `setup` + `view` 打印。

验收：

- `pnpm typecheck`、`pnpm test` 通过。
- `pnpm check:engine` 通过。
- 不修改 bgx/bgx_seasons。

### P1 A2 最小循环（1–2 天）

交付：

- `actorOf`、A2 主循环、随机合法候选（draft/organize/dice/end-turn）。
- `scripts/a2.ts --games N --seed S`。
- 1000 局二人局；每局记录结果/步数/非法。

验收：

- 1000 局无崩溃；非法动作 = 0（随机候选必须合法）。
- 同 seed 两次运行结果一致（state hash/结果一致）。
- 单局 guard 生效。

### P2 view-only 候选：普通动作（3–5 天）

交付：

- `draft-pick`、`organize`、`draft-dice`、`summon`、`end-turn`。
- 候选排序/去重/上限。
- 每个动作 golden fixture。

验收：

- 完整二人局可结束；非法率 < 1%。
- 候选生成只读 view（代码审查 + 测试断言）。
- `organize` 组合上限生效。

### P3 pendingChoice + 支付（1–2 周）

交付：

- 11 种 `pendingChoice` 候选。
- `activate`、`transmute`、`use-badge`、`steadfast`。
- `paidSources` 变体。
- 未知 kind fail closed。

验收：

- 1000 局非法率 < 0.1%。
- 每个 kind 至少 1 个 golden。
- 无 `UnknownChoiceKind`（覆盖完整）。

### P4 启发式策略 v1（3–5 天）

交付：

- 特征提取、权重、参数 schema。
- 对随机/贪心 baseline 的评估。
- 决策耗时统计。

验收：

- 对随机合法 ≥ 90% 胜率。
- 对贪心 baseline ≥ 60%（先测，达不到就调特征）。
- 决策 p95 < 50ms（A2）。

### P5 进化自对弈（1 周）

交付：

- 种群、变异/交叉、锦标赛、精英、hall of fame。
- 固定种子训练/验证。
- checkpoint/resume。
- 指标 JSONL + 汇总。

验收：

- 10 代可跑完；验证集胜率有提升或至少不退化。
- 同 genome/seed 可复现。
- 无验证集泄漏。

### P6 A1 socket runner（3–5 天）

交付：

- 账号注册/登录/cookie jar。
- 建房/加入/开局/连接/join。
- 行动门控、actionId、超时、重试、重连。
- 4 房/8 bots 调度。

验收：

- 本地训练服完成 20 局二人四季；非法 = 0。
- 断线重连 1 次后继续。
- 卡住 watchdog 能 abort。

### P7 契约/parity/晋升（2–3 天）

交付：

- A1/A2 parity 检查。
- 参数晋升脚本 + `current` 原子切换。
- 引擎/协议 hash 门禁。
- canary 日志。

验收：

- 固定 view 上动作一致率 ≥ 99%。
- 引擎 hash 不匹配时拒绝启动。
- 晋升/回滚可用。

### P8 8 bots 长稳（2–3 天）

交付：

- systemd units + cgroup。
- 4 房并发 24h soak。
- 监控：RSS、DB 大小、非法率、p95、生产延迟。
- 运行手册。

验收：

- 24h 无人工干预；RSS < 512MB。
- 训练 DB 增长可控；生产 `bgx` p95 无显著变化。
- 故障恢复：重启 arena 自动继续。

### P9 之后（另立计划）

- 16 bots / 8 房（资源允许时）。
- 四人四季 adapter。
- 其他游戏 adapter（reversi/plane-bomb/yatzy）。
- 价值网络/CFR/OpenSpiel 研究（需 GPU/时间，另立项）。
- 可选 dry-run 校验端点（需改 BGX，另立项）。

---

## 13. 验收清单（整体）

- [ ] 不修改 `boardgamex` / `bgx_seasons` 源码。
- [ ] 训练 server 独立端口/DB/cgroup。
- [ ] A2 1000 局非法率 < 0.1%。
- [ ] A1 20 局真实协议非法率 0。
- [ ] A1/A2 固定 view 动作一致率 ≥ 99%。
- [ ] 引擎 hash 门禁生效。
- [ ] 8 bots / 4 房 24h 稳定，RSS < 512MB。
- [ ] 生产 BGX 延迟无显著变化。
- [ ] 参数晋升/回滚可复现。
- [ ] 工作日志完整。

---

## 14. 风险登记

| 风险 | 影响 | 缓解 |
|---|---|---|
| 引擎/view 漂移 | A2/A1 非法或行为分叉 | lock + hash + golden + fail closed |
| 候选生成不全 | 卡住/非法 | 分阶段覆盖 + golden + 非法率阈值 |
| 隐藏信息泄漏 | A1 表现虚高 | 只传 view；review；A1/A2 parity |
| 支付来源构造错 | summon/activate 非法 | 先自动支付；少量变体；A2 验证 |
| A1 卡住 | 房间永久 active | watchdog + abort + 重建 |
| 断线 | 对局停摆 | 重连 + snapshot + 超时 |
| 资源竞争 | 生产变慢/OOM | cgroup + 8 bots + 监控 + 暂停开关 |
| DB 膨胀 | 磁盘满 | 独立 DB + 7 天保留 + 上限 |
| 过拟合 | 验证集虚高 | 固定种子/验证集/hall of fame |
| 训练作弊 | 行为不可迁移 | view-only 强制 + parity |
| 依赖升级 | 突然全挂 | lock + 显式升级 + canary |
| 账号/cookie 泄漏 | 安全 | 600 权限 + 不入 git + 脱敏 |

---

## 15. 新 session 开工顺序

1. 读本文件 + `docs/WORKLOG.md`。
2. 确认上游状态：
   ```bash
   cd /home/squid/DSH_workspace/boardgamex
   git status --short
   cd /home/squid/DSH_workspace/bgx_seasons
   git status --short
   ```
   不应有本项目的改动。
3. 确认训练服/生产服：
   ```bash
   systemctl status bgx.service --no-pager
   curl -fsS http://127.0.0.1:8787/healthz
   ```
4. 构建/确认引擎：
   ```bash
   cd /home/squid/DSH_workspace/boardgamex
   pnpm --filter @bgx/seasons build
   node -e "import('@bgx/seasons/server').then(m=>console.log(Object.keys(m.default)))"
   ```
5. 进入 `bgx-seasons-ai`，按 P0 开始。
6. 每完成一个阶段，更新 `docs/WORKLOG.md`，跑验收命令。
7. 任何需要改 BGX 的想法，先停下，记录到 `docs/DECISIONS.md`，不要直接改。

---

## 16. 附：协议速查

### 16.1 HTTP

- `GET /api/me`：无会话自动建游客，Set-Cookie `bgx_sid`。
- `POST /api/auth/register` `{username,password,name?}`。
- `POST /api/auth/login` `{username,password}`。
- `GET /api/games`。
- `POST /api/matches` `{gameId,visibility,options?}`。
- `POST /api/matches/:id/join`。
- `POST /api/matches/:id/start`。
- `POST /api/matches/:id/abort`。
- `POST /api/matches/:id/rematch`。
- `GET /api/matches/:id`。
- `GET /healthz`。

### 16.2 Socket

- `join {t:'join',matchId}` -> `snapshot {t:'snapshot',view}`。
- `action {t:'action',matchId,actionId,action}` -> `update {t:'update',view,events}` 或 `error`。
- `leave {t:'leave',matchId}`。
- `chat` 不使用。

### 16.3 关键约束

- 动作无服务端倒计时；bot 必须自己 watchdog。
- `actionId` 幂等；重发复用同一 id。
- `start` 仅房主；`join` 仅 waiting。
- `private` 房不进大厅；训练专用。
- `buildView` 按座位裁剪；A1 只信自己的 view。
- socket 路径固定 `/socket.io`；REST 无前缀直连训练服。

---

## 17. 附：初始参数与 baseline

- baseline-random：从候选均匀随机（seeded）。
- baseline-greedy：只选即时卡牌分最高的候选；平局按稳定顺序。
- champion-v0：手工权重（见 7.6）。
- 评估顺序：random -> greedy -> champion-v0 -> 进化 champion。
- 任何新 genome 必须先过 random ≥ 90%、greedy ≥ 50%，才进入正式种群评估。

---

## 18. 附：命名

- 项目：`bgx-seasons-ai`
- 训练服：`bgx-train`
- 竞技进程：`bgx-seasons-arena`
- 策略：`heuristic-v1`
- 参数目录：`/var/lib/bgx-seasons-ai/policies/seasons-2p/`
- 日志事件：`game_start`、`action`、`game_end`、`illegal_action`、`parity_mismatch`、`engine_drift`、`resource_limit`

---

## 19. 变更记录

- 2026-12-05：初版。确定 A3、二人四季、8 bots、独立训练服/DB、启发式 + 进化、不修改 BGX。
