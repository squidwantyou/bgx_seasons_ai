# Genome v3 联赛式进化（League Evolution）

## 目的

`evolve-v3.ts` 的阶段式进化对手池固定为 `random + greedy`，适合从零找 base/元素权重，但拿到的 champion 只是「对弱对手强」，对已有的强 v3 基因组（历史 champion、人类先验、以后训练出的 NN）未必更强。

联赛式进化把**对手换成指定的 v3 基因组**，只优化与强对手的头对头胜率；验收也在独立的 1000 局验证集上完成。这是 `docs/STRENGTHENING.md` §3.B 建议的 champion league / PSRO 的第一步，也是把 Genome v3 先做强、再迁移到 NN 的基线工程。

## 设计（遵循 `docs/GENOME_V3_DESIGN.md` §7 与 `docs/STRENGTHENING.md` §5）

- 种群 64，每基因组每代训练 96 局 = 48 个种子 × 先后手各 1 局（同一局种子换座位各打一次），对手为参数中的全部 v3 基因组。
- 每代：评估全体 → 精英 4 个原样保留 → 其余 60 个从全体做 size-3 锦标赛选父母 → 均匀交叉 + 0.2 概率变异（全部 2699 个参数基因）→ 新种群。
- 训练种子 `seedBase + generation*seedStride`，`seedStride` 默认 `max(100, gamesPerGenome/2)`（保证相邻代种子不重叠；每基因组 480 局时步长 240）；验证种子独立（`validationSeedBase`）。
- 训练适应度 = `evaluatePolicy` 的 `winRate + 0.005 * avgMargin`，再减去与旧 `evolve-v3.ts` 相同的正则项（`fitnessOf`）。
- 验收：每次 CLI 调用结束时，对当前 champion 跑 `validationGames` 局（默认 1000，单进程），要求胜率 ≥ `minWinRate`（默认 0.55）且高于起始基因组验证胜率；通过才写 `champion.json`，否则保留起始基因组。
- 可断点续跑：每代后写 `checkpoint.json`（含 population、lastChampion、baseValidation）；`resume` 时复用，`generationsLimit` 支持分块续训。
- 可选 `eliteCount`、`tournamentSize`、`sigma`、`gamesPerGenome`、`workers`、`workerPath`、`seedStride`。

## 文件

| 文件 | 作用 |
|---|---|
| `src/evo/league-batch.ts` | `evaluateLeagueBatch`：对若干 genome 统一评估（对手是 `OpponentV3Spec` 参数而不是文件），返回 `GenomeScore`。 |
| `src/evo/evolve-league.ts` | `runLeagueEvolution`：联赛循环、验收、checkpoint/champion/summary 落盘；`workers>1` 时用子进程 `workerPath` 并行。 |
| `scripts/evolve-league.ts` | CLI：解析 `--out-dir/--start/--opponents/--population/...`，加载基因组与引擎。 |
| `scripts/evolve-league-worker.ts` | 子进程入口：读 job JSON，调 `evaluateLeagueBatch`，写结果 JSON。 |
| `test/league.test.ts` | 镜像自对弈可复现 + 小联赛续跑。 |

## 用法

本地（或任何有 `dist-bundle/` 的机器）：

```bash
pnpm build            # 产出 dist/
pnpm exec tsx scripts/evolve-league.ts \
  --out-dir evolve-league/r1 \
  --start data/evolve-v3/champion.json \
  --opponents data/evolve-v3/champion.json \
  --population 64 --games 96 --generations 100 --generations-limit 10 \
  --workers 8 --worker-path dist-bundle/evolve-league-worker.mjs \
  --seed-base 1000000 --validation-seed-base 2000000 \
  --validation-games 1000 --elite 4 --tournament 3 --sigma 1 \
  --min-win-rate 0.55
```

- `--generations` 是总代数；`--generations-limit` 是本次调用最多再跑几代。
- `--min-win-rate` 默认 0.55；`--workers 0` 时进程内串行评估。
- `--elite 0` 会关闭精英保留（不建议）。
- 多个对手用逗号分隔：`--opponents a.json,b.json`。
- 续跑：同一条命令加 `--resume`（读 checkpoint 里的 `baseGenome`/`population`；checkpoint 的配置必须与本次参数完全一致，`--start` 不再决定种群）。

产物：

- `checkpoint.json`：可由 `resume` 复用的完整状态。
- `metrics.jsonl`：每代一行 `{generation, bestFitness, meanFitness, championWinRate, championAvgMargin, elapsedSec, rssMb}`。
- `summary.json`：最后一次调用的验收记录（`baseValidation`、`candidateValidation`、`accepted`、`championId`）。
- `champion.json`：仅验收通过才写；格式带 `params` 与 `validation`，可直接作为 `--start` / `--opponents`。
- `.jobs/`：worker 输入/输出（调试用，可在提交时忽略）。

## 2026-12-30 首次正式运行（af3）

- 机器：`ssh af3`（16 vCPU、62 GB、NVIDIA A10G；按夜间时段使用），Node v22.23.5 装在 `~/node-v22.23.5-linux-x64`。
- 约束（主人 m00488）：**只准用一半 CPU 和一半内存**。实现为 8 workers（16 vCPU 的一半），每个 worker `--max-old-space-size=1024`，父进程 `--max-old-space-size=2048`；实测 RSS 父 ~130 MB + 8×~150 MB，远低于 31 GB 上限。
- 对手：旧的 Genome v3 champion `e816f55f0506f071`（random 96.8% / greedy 95.2% / 1000 局 96.0%）。起始基因组 = 同一个 champion。
- 配置：pop 64 × games 96 × 100 代，分 10 代一块续跑；训练种子 1,000,000，验证种子 2,000,000，1000 局验收，`minWinRate 0.55`；`elite 4`、`tournament 3`、`sigma 1`。
- 机制：`scripts/evolve-league.ts` 的 CLI 额外支持 `--min-win-rate`，默认 0.55；`evolve-league.ts` 写 checkpoint 每代一次。
- 预计：每代约 96s（af3 0.1s/局量级），10 代块 ≈ 15 min + 初始化/末尾验证（各 1000 局，单进程）≈ 2–3 min。
- 结果记录：见 `docs/LEAGUE_EVOLUTION.md` 末尾「结果」或 `docs/WORKLOG.md`（跑完后补）。

## 结果

### r1：pop 64 × 96 局 × 10 代（2026-12-30 17:17–17:34 UTC+8）

- 训练集每代挑出的最优从 0.5417 到 0.6250（第 5/7 代）不等，但波动大、meanFitness 在 0.42–0.52 之间摆；10 代后候选 `a3b3f59f8372715b` 在独立 1000 局上 **508W/488L/4D = 50.8%**，起始基因组 499W/499L/2D = 49.9%，验收门槛 0.55 → **未通过**。
- 结论：**96 局/基因组（σ≈5pp）的选择几乎是在挑噪声**；gen10 训练 60.4% 与验证 50.8% 的 10pp 落差说明过拟合到 48 个训练种子。约 6.1 万局的 r1 没有让 genome 真正变强。

### r2：改用 5bf8 作起点、加局数（2026-12-30 17:57 UTC+8 起，af3）

- 起点/对手：`data/bga/genome-outcome-2.json`（线上 `5bf8030e11bfb055`，旧文档记录对 v3 2000 局 55.47%）；训练 vs 5bf8 镜像，验收也在 2000 局 vs 5bf8，目标是产出相对 5bf8 仍显著更强的 genome（即对 v3 至少 ~+11pp 量级）。
- 配置：pop 32 × games 480 × 20 代，8 workers（一半 CPU），每 worker 1GB heap + 父进程 2GB（一半内存之内）；`--seed-base 1000000 --validation-seed-base 2000000 --validation-games 2000 --elite 4 --tournament 3 --sigma 1 --min-win-rate 0.53`；训练种子步长 240。
- 目的：降低选择噪声（σ≈2.6pp）、从更强基线起步、先看「本地 GA 能否继续推高 5bf8」；若 20 代后仍无显著提升，就不要继续在同一策略上砸局数，转去改搜索策略（更大变异/不同起点）或直接做 NN。
- 产物目录 af3 `~/seasons-ai/evolve-league/r2/`，日志 `r2.log`；跑完把结果补到这里与 WORKLOG。

## 当前线上基线（重要）

chushou 线上 `genome.json` 的 id 是 **`5bf8030e11bfb055`**（BGA 人类先验候选，文档记录对 v3 2000 局 55.47%）。按 2026-12-19 授权，想更新 chushou 必须**对 `5bf8030e11bfb055` 独立验证更强**，而不是只对 v3 强。

```bash
pnpm exec tsx --tsconfig tsconfig.runtime.json scripts/evaluate-v3.ts \
  --genome data/evolve-league/r1/champion.json \
  --opponent data/bga/genome-outcome-2.json \
  --games 1000 --seed check-chushou --out data/bga/eval-r1-vs-outcome-2.json
```

- `data/bga/genome-outcome-2.json` 的 id 就是 `5bf8030e11bfb055`；chushou 的 `genome.json` 是裸 params，不能被 `--opponent` 直接读取，所以用这份带 `params` 的源文件。两边默认都带 draftPrior（`createScoreContextV3` 的 `options.draftPrior ?? true`），与 chushou 线上 `createSeasonsBrain` 的调用一致。
- 该脚本的 `winRate` 只把 draws 记 0.5、不计 failures；要按 STRENGTHENING §5 的口径看「0 失败」和 Wilson 区间。
