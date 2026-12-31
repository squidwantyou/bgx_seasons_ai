# bgx-seasons-ai

在 BGX 上对局的**四季 AI**。**独立于 BGX 仓库**，不修改 `boardgamex` / `bgx_seasons`。

当前状态：**P0–P8 已完成**（30 分钟 4 房 soak 通过；24h soak 待按手册跑）；**Genome v3 Stage 0–E 已完成**，champion `e816f55f0506f071`，1000 局验证 **96.0%**（random 96.8%、greedy 95.2%）；已打包上线 chushou；**BGA 真实对局已导入，因果 draft 先验已接进季节 AI 并上线**（胜负先验 scale 2，2000 局对 champion **55.47%**，对 random 96.4%、greedy 95.5%）（2026-12-06）。

> **部署授权（2026-12-19）**：验证出比 chushou 线上更强的 AI 后，直接更新 chushou（重打包 `engine.mjs` / 替换 `genome.json`，按需重启 `bgx-chushou`），不用再等主人批准；保留回滚与 worklog。

- 技术方案：A3 = A2 进程内批量自对弈训练 + A1 真协议 socket 对局验证，共用 view-only 策略与候选生成。
- 首个目标：二人四季（seasons 2p），8 bots / 4 局并发。
- 训练隔离：独立训练 server `127.0.0.1:8791`、独立 DB `/var/lib/bgx-train/bgx.db`、独立 cgroup `bgx-train.slice`。
- 不做：修改 BGX、给四季加完整 `legalActions`、LLM/神经网络、浏览器自动化、在线学习。

完整技术选型、架构、开发规范、测试要求、P0–P9 路线图、验收清单和协议速查：

**完整规范：[docs/SPEC.md](docs/SPEC.md)**

工作日志：[`docs/WORKLOG.md`](docs/WORKLOG.md)

---

## 快速开始

依赖同级仓库 `../bgx_seasons` 与 `../boardgamex`（pnpm `link:` 引用，只读）。

```bash
cd /home/squid/DSH_workspace/bgx-seasons-ai
pnpm install
pnpm typecheck && pnpm test
pnpm check:engine   # 引擎指纹锁校验
pnpm smoke          # 最小冒烟
pnpm a2 --games 1000 --seed a2 --out data/a2-1000.json
pnpm evaluate --games 1000 --seed p4 --opponent random --out data/eval-random.json
pnpm evolve:v3
pnpm evolve --generations 10 --population 8 --games 16 --validation-games 60 --seed evo1 --out-dir data/evo
pnpm a1 --games 20 --concurrency 4 --seed a1 --out data/a1.json   # 只指向训练服 8791
pnpm parity --samples 500                  # A1/A2 固定 view 决策一致性
pnpm promote --champion data/evo/champion.json --source evo   # 晋升 current
pnpm promote --rollback                    # 回滚到 previous
pnpm a1 --games 1 --policy-dir data/policies/seasons-2p       # 用 current 参数，启动日志有 policy.canary
pnpm arena --minutes 30 --seed soak --out-dir data/soak       # 4 房常驻循环 + 指标 JSONL
pnpm soak:report --metrics data/soak/metrics.jsonl            # 汇总 RSS/非法/生产延迟/DB 增长
pnpm genome3                                        # Genome v3 注册表（2699 基因）；--json / --out 导出
pnpm warmstart --games 10000 --seed-base 1 --out-dir data/warmstart  # Stage 0 warm start + 验证
pnpm verify:champion --champion data/evolve-v3/champion.json --games 1000 --seed-base 200000  # 复验 champion
pnpm evaluate:v4 -- --genome data/evolve-v4/best.json --pairs 40 --seed-base 630000 --out data/evolve-v4/bench.json --opponent v3=data/evolve-v3/champion.json --opponent r6=data/evolve-league-r6-candidate.json
pnpm migrate:v5 -- --from data/evolve-league-r5-champion.json --out data/evolve-v5/start.json
pnpm evaluate:v5 -- --genome data/evolve-v5/start.json --pairs 300 --seed-base 670000 --opponent r5=data/evolve-league-r5-champion.json
pnpm build:v5-ga   # 打 dist-bundle/evolve-v5.mjs，供没有 node_modules 的远程机直接 node 运行
pnpm evolve:v5 -- --out-dir data/evolve-v5/mut-13m --population 10 --games 32 --generations 30 --hard-seed-count 3 --hard-seed-attempts 200 --seed-base 13000000 --validation-seed-base 30000000 --validation-games 600
pnpm evolve:v4 -- --start data/evolve-league-r5-champion.json --population 5 --generations 2 --pairs 4 --workers 3 --opponent v3=data/evolve-v3/champion.json --opponent r6=data/evolve-league-r6-candidate.json --out data/evolve-v4
```

- `src/engine/a2.ts`：单局 A2 主循环（view-only 决策，非法动作直接抛错）。
- `src/policy/candidates.ts`：view → 合法候选（轮抽/组牌/选骰/召唤/激活/转换/徽章/结束回合 + 11 种 pendingChoice；上限 200，canonical 排序；未知 kind fail closed）。
- `src/contract/engine-lock.ts`：引擎 dist 指纹；上游任何变化都 fail closed。
- `scripts/a2-coverage.ts`：统计自对弈实际触发的 `pendingChoice` / key / 动作类型（自然对局覆盖 9/11 种 choice，11/11 由 golden 测试覆盖）。
- `src/policy/features.ts` + `heuristic.ts`：view-only 加权启发式（heuristic-v1），所有特征折算为终局得分；`greedy.ts` 是只看出牌的 baseline。
- `src/policy/schema3.ts` + `features-v3.ts` + `heuristic-v3.ts`：2699 基因注册表与 v3 打分适配层（cardTime 12 季、macro 9 动作组、pair 低秩）；默认 genome 与 v1 逐候选/逐局零交互等价，已由 `test/zero-interaction.test.ts` 覆盖，尚未接 A2/A1 默认路径。
- `src/policy/warmstart.ts` + `scripts/warmstart.ts`：Stage 0 warm start，用 heuristic-v1 对 random/greedy 跑训练 seed，按“牌×季节”最终分差的 shrink 估计初始化 cardTime/timeBias（macro/pair 置 0）；10k 局单进程 **919s**、峰值 RSS **158MB**、729,367 条观测；warm genome `3804928f6468334c` 在 1000 局验证集 **88.4%**（默认 genome 86.7%），random 91.2%、greedy 85.6%。
- `src/policy/schema4.ts` + `src/policy/planner-v4.ts` + `scripts/evaluate-v4.ts` + `scripts/evolve-v4.ts`：**Genome v4（新结构）** = 完整 v3 `prior` + `planner`（候选数/差距阈值/playouts/月份窗）；play 阶段用 prior 取候选，再整局 rollout 选终局分差最大的动作。best 基因 `b7c56992fb29ea26`（candidateLimit=6、minMonth=12、maxMonth=35），对 v3（`data/evolve-v3/champion.json`）与 r6 候选的 benchmark 见 `docs/GENOME_V4_DESIGN.md`。
- `src/policy/schema5.ts` + `features-v5.ts` + `heuristic-v5.ts` + `migrate-v5.ts` + `src/evo/evolve-v5.ts` + `scripts/evolve-v5.ts`：**Genome v5 先验**（2026-12-31，按主人设计精简）：**1435 基因**（权重 6、动作 13、骰子 6、标准池 50 张牌、季节/宏观/牌牌），`EV = cards.value + CTX`；骰子奖励全部软编码，默认提高抽牌与唤能。初始 card value 可用澳门分表（50/50 按 id 对上，只做保持排序的线性缩放）；v5 league GA 当前是 **mutation-only / 每次只改一个基因**，双起点、全基因、r5+r6 训练、r6 验证、代表对局上终局得分更高的预筛；`pnpm build:v5-ga` 可打远程单文件。v3→v5 热启动在非骰子动作上逐项等价；pilot 与公平测试见 `docs/GENOME_V5_DESIGN.md`。**尚未部署**，线上仍是 r5 `35b0508a95ab3909`；v5 目前没有 planner。
- `scripts/evolve-v3.ts` + `src/evo/evolve-v3.ts`：Stage A–E 分阶段进化（A base 317 / B 牌残差+timeBias 297 / C cardTime 1140 / D macro 90 / E pair 1140；32 个体、64 局/代、每代原子 checkpoint）。10 小时全量结果：A 96.1%、B 95.5% 回滚、C 95.9%、D 96.0%、E 96.0%；最终 champion `e816f55f0506f071` 验证 **96.0%**（random 96.8%、greedy 95.2%）。
- `scripts/evaluate.ts`：heuristic 对 random/greedy 的 1000 局评估（座位交替、决策耗时 p50/p95/p99）。P4 实测：对 random **91.05%**、对 greedy **81.6%**，决策 p95 **0.016ms**。
- `src/a1/`：账号注册/登录 + cookie jar（600）、HTTP + Socket.IO、建房/加入/开局/join、行动门控、actionId 幂等重发、错误重试、断线重连、watchdog、4 房并发调度。P6 实测：训练服 20 局 **0 失败 / 0 非法**、40s；强制断线 1 次后继续；watchdog 能在 5s 无 view 后 abort。
- `src/policy/decide.ts`：A1 与 parity 共用的 `decideAction`（候选生成 + 剔除非法 + 策略决策 + 动作必须在候选内）。
- `src/policy/store.ts` + `scripts/promote.ts`：参数版本库（`versions/<id>.json` + `current.json`），同目录临时文件 + rename 原子写；current 记录引擎指纹，启动加载时与 engine.lock.json 不一致即拒绝；`--rollback` 回到 previous。
- `scripts/parity.ts`：从 A2 自对弈采样固定 view，重放 A1 决策路径并校验 `canAct`；P7 实测 500/500 一致、canAct 失败 0。
- `src/a1/` + `scripts/arena.ts`：8 bots / 4 房常驻 supervisor，每 batch 写 `metrics.jsonl`（RSS、可用内存、DB 大小、生产 healthz 延迟、非法数），`state.json` 支持重启续跑；RSS > 512MB 自杀交给 systemd 重启。部署单元与手册见 `deploy/`（`bgx-train.slice`、`bgx-train.service`、`bgx-seasons-arena.service`、`arena.env.example`、`deploy/README.md`）。
- `src/evo/` + `scripts/evolve.ts`：8 个体、锦标赛选择、均匀交叉、三角变异、精英保留、hall of fame；训练/验证 seed 分段隔离，checkpoint 每代原子落盘、可 resume。P5 实测（seed evo1，10 代）：champion `488a99d52a8b4133` 验证集 **86.7%**，默认参数同验证集 **80.0%**；从零重跑逐代与 champion id 完全一致。

## 设计要点

- **A2** 直接 import `@bgx/seasons` 的公开 `seasons` 引擎，用 `seasons.view(state, seat, true)` 生成与服务器同源的 view。
- **A1** 用 fetch + `socket.io-client`，走真实 HTTP/Socket.IO，private 房，8 bots / 4 房。
- A1/A2 共用 `SeasonsPolicy` 和 `CandidateGenerator`；参数是不可变 JSON 快照 + `current` 指针，每局开始前加载。
- v1 不做前瞻搜索（A1 无法本地模拟）；策略是 view-only 加权启发式，用进化式自对弈调参。
- 引擎/view 漂移必须 fail closed；未知 `pendingChoice.kind` 不随机，abort + 告警。
- 任何训练都不碰生产 BGX 进程/DB；训练局 private，不写生产库。

## 安全边界

- 不修改 `/home/squid/DSH_workspace/boardgamex` 与 `/home/squid/DSH_workspace/bgx_seasons` 的源码。
- 不把账号、cookie、训练 DB、日志提交进 git。
- 训练 server 只绑 `127.0.0.1`；资源上限由 cgroup 强制。
- 不主动发聊天；不对真人做自动匹配。

## 新 session 开工

1. 先读 [`docs/SPEC.md`](docs/SPEC.md) 和 [`docs/WORKLOG.md`](docs/WORKLOG.md)。
2. 检查上游仓库没有本项目的改动。
3. 确认生产 `bgx.service` 健康。
4. 按 SPEC 的 P0 开始；每阶段结束更新 WORKLOG。

## Genome v3

`pnpm genome3` 打印基因注册表；`pnpm warmstart` 做 Stage 0 warm start；`pnpm evolve:v3` 跑 Stage A–E（每代写 `data/evolve-v3/checkpoint.json`，可 `--resume`）。

Stage A–E 最终结果：A base 317（96.1%，accepted）、B 牌残差+timeBias（95.5%，rejected）、C cardTime 1140（95.9%，accepted）、D macro 90（96.0%，accepted）、E pair 1140（96.0%，accepted，与 D 同 genome）。最终 champion `e816f55f0506f071`；1000 局验证 96.0%、0 失败，A–E 合计约 11.3h、峰值 RSS 约 260MB。产物在 `data/evolve-v3/`（gitignore）。

## 部署到 chushou

`chushou`（小触手）用打包好的单文件引擎上线，不直接跑本仓库源码：

```bash
# 1. 重新打包 champion 与引擎到 chushou
pnpm build:chushou-engine
# 等价于 --out-dir /home/squid/DSH_workspace/chushou/src/games/seasons

# 2. 换 genome 不需要重新打包：直接替换
#    chushou/src/games/seasons/genome.json
#    （适配器每 3 秒按 mtime 热加载；非法 JSON 会保留旧 genome）
```

`engine.mjs` 由 `src/chushou/engine-entry.ts` esbuild 打包，包含候选生成、v3 打分、
genome 校验；`genome.json` 是纯参数。当前 champion `ca06179329be75c1`（r3，2026-12-30 21:03 上线，已通过 v3/r2/r3 系列验收）已上线，
在 chushou 仓库 `src/games/seasons/` 下；历史 champion `e816f55f0506f071`、`1eef8bd6801b25fa`、BGA 先验候选 `5bf8030e11bfb055`（2026-12-06）留档。
`genome.json` 直接替换即可，适配器 3s 热加载；回滚用 `git checkout` 旧 genome 后重启。

## BGA 真实对局

`alpha_seasons.tar.bz2` 里有 5,955 个 BoardGameArena 四季对局。用流式导入（不整包解压）提取人类 draft 偏好与卡牌→胜负先验，再注入 Genome v3、在 A2 里和 champion 对打。完整数据审计、JSON 结构、卡牌映射、模型指标与复现命令见 [`docs/BGA_DATA.md`](docs/BGA_DATA.md)。

```bash
pnpm bga:import      # data/bga/{games,draft}.ndjson + summary.json
pnpm bga:cards       # data/bga/cards.json（95 张元数据 + v3 默认 draft 分）
pnpm bga:draft       # 人类 draft 偏好（Bradley–Terry，holdout top-1 57.2%）
pnpm bga:outcome     # 卡牌→胜负 logistic（holdout ~67%）
pnpm bga:eval --genome data/bga/genome-outcome-2.json --opponent champion --games 2000
```

当前候选 `data/bga/genome-outcome-2.json`（id `5bf8030e11bfb055`）：对 champion 2000 局 **55.47%**，对 random/greedy 仍为 96.4/95.5%。小比例先验有效；放大到主导 draft 会掉到 44.7%，因为会把人类爱选但当前策略打不动的高费牌塞进牌组。

## 提升路径

见 [`docs/STRENGTHENING.md`](docs/STRENGTHENING.md)：当前 96% 是对 random/greedy 的
离线指标，不等于对人类强度；文档列出联赛自对弈、对手建模、确定化搜索、公开对局
复盘等下一步，以及每项的验收口径。

## Draft-only engine

Draft decisions are separated from play in `src/draft/`.  The live prior scores the
current pack (`pnpm draft:decide`), while the offline flow reconstructor uses a
finished game's next-pack and final-deck constraints (`pnpm draft:benchmark`).
See `docs/DRAFT.md` for the 61.9% causal vs 95.3% replay benchmark and its caveat.
