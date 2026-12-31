# Genome v3 联赛式进化（League Evolution）

> 2026-12-31：v3 线性 genome 系列按主人指示停止进化；新结构 **Genome v4 = v3 prior + rollout planner** 见 [`GENOME_V4_DESIGN.md`](GENOME_V4_DESIGN.md)（benchmark：对 v3 `e816` 77.50%、对 r6 候选 `3db0` 78.75%，160 局）。

## 目的

`evolve-v3.ts` 的阶段式进化对手池固定为 `random + greedy`，适合从零找 base/元素权重，但拿到的 champion 只是「对弱对手强」，对已有的强 v3 基因组（历史 champion、人类先验、以后训练出的 NN）未必更强。

联赛式进化把**对手换成指定的 v3 基因组**，只优化与强对手的头对头胜率；验收在独立验证集上对**全部历史已接受版本（系列）逐个**完成。这是 `docs/STRENGTHENING.md` §3.B 建议的 champion league / PSRO 的第一步，也是把 Genome v3 先做强、再迁移到 NN 的基线工程。

**2026-12-30 主人的新规则（m01357）**：以后新 genome 的验证必须**稳定赢过全部之前的系列版本**，当前系列 = v3 champion `e816f55f0506f071` + r2 champion `1eef8bd6801b25fa` + r3 champion `ca06179329be75c1`（r3 于 2026-12-30 21:00 通过系列验收）。实现为 `--series-opponents`：每个系列对手独立 `validationGames / 对手数` 局，逐对手要求 `winRate ≥ minWinRate` 且 95% Wilson 下界 `> 0.5`；全部通过才接受。

## 设计（遵循 `docs/GENOME_V3_DESIGN.md` §7 与 `docs/STRENGTHENING.md` §5）

- 默认种群 64、每基因组每代训练 96 局 = 48 个种子 × 先后手各 1 局（同一局种子换座位各打一次），对手为 `--opponents` 里的 v3 基因组；实际运行用参数覆盖（r2/r3 用种群 32 × 480 局）。
- 每代：评估全体 → 精英 4 个原样保留 → 其余 60 个从全体做 size-3 锦标赛选父母 → **均匀交叉**（每基因 45% 父本 / 45% 母本 / 10% 均值）→ **分组变异**（每个基因按 `GENE_SPECS` 的 `mutationProbability` 掷骰、`mutationSigma` 扰动；不同组概率不同，如 weights 0.7、actions 0.35、card 残差 0.05）→ 新种群。变异和交叉**同时**作用于每个子代；连兜底子代也走「双亲交叉 + 变异」，不会退化成纯变异。
- 训练种子 `seedBase + generation*seedStride`，`seedStride` 默认 `max(100, gamesPerGenome/2)`（保证相邻代种子不重叠；每基因组 480 局时步长 240）；验证种子独立（`validationSeedBase`）。
- 训练适应度 = `evaluatePolicy` 的 `winRate + 0.005 * avgMargin`，再减去与旧 `evolve-v3.ts` 相同的正则项（`fitnessOf`）。`--fitness-mode series-min` 改用 **各训练对手胜率的最小值** + `0.005 * avgMargin` − 同正则项（`leagueFitnessOf`），直接对齐「每条腿都不能拖后腿」的系列验收口径。
- **跨代累计评估**：同一 genome（精英会被保留重评）在不同 seed 集合上的成绩累加进 checkpoint 的 `evalHistory`，排名与 `metrics` 使用累计后的有效分；新子代仍只有本代证据。目的：压低 r4 暴露的 480 局/基因组单代选择噪声（winner's curse）。
- 验收：每次 CLI 调用结束时，对当前 champion 在 `series` 对手上跑 `validationGames` 总局数（默认 1000，单进程；按对手数均分，例如两个系列对手各跑 2000 局需 `--validation-games 4000`）。逐对手要求 `winRate ≥ minWinRate` 且 95% Wilson 下界 `> 0.5`（胜/和局都按 wins 计，保守），并且整体胜率 ≥ `minWinRate`、高于起始基因组验证胜率；全部通过才写 `champion.json`，否则保留起始基因组。`record.seriesChecks` 记录每个对手的局数、胜率、Wilson 下界与是否通过。
- 可断点续跑：每代后写 `checkpoint.json`（含 population、lastChampion、baseValidation）；`resume` 时复用，`generationsLimit` 支持分块续训。checkpoint 配置包含 `opponents` 与 `series`，旧 checkpoint（没有 `series`）不能直接 resume，需要开新目录。
- 可选 `eliteCount`、`tournamentSize`、`sigma`、`gamesPerGenome`、`workers`、`workerPath`、`seedStride`、`seriesOpponents`、`fitnessMode`（`average`/`series-min`，默认 `average`）。checkpoint 配置含 `fitnessMode`，旧 checkpoint（没有该字段）不能 resume，需开新目录。

## 文件

| 文件 | 作用 |
|---|---|
| `src/evo/league-batch.ts` | `evaluateLeagueBatch`：对若干 genome 统一评估（对手是 `OpponentV3Spec` 参数而不是文件），返回 `GenomeScore`。 |
| `src/evo/evolve-league.ts` | `runLeagueEvolution`：联赛循环、验收、checkpoint/champion/summary 落盘；`workers>1` 时用子进程 `workerPath` 并行。 |
| `scripts/evolve-league.ts` | CLI：解析 `--out-dir/--start/--opponents/--population/...`，加载基因组与引擎。 |
| `scripts/evolve-league-worker.ts` | 子进程入口：读 job JSON，调 `evaluateLeagueBatch`，写结果 JSON。 |
| `test/league.test.ts` | 镜像自对弈可复现 + 系列逐对手验收 + Wilson 下界 + 小联赛续跑。 |

## 用法

本地（或任何有 `dist-bundle/` 的机器）：

```bash
pnpm build            # 产出 dist/
# 例：从 r2 champion 继续，验证须通过 v3 + r2 全系列（每个对手 2000 局）
pnpm exec tsx scripts/evolve-league.ts \
  --out-dir evolve-league/r4 \
  --start data/evolve-league-r2-champion.json \
  --opponents data/evolve-league-r2-champion.json \
  --series-opponents data/evolve-v3/champion.json,data/evolve-league-r2-champion.json \
  --population 32 --games 480 --generations 20 \
  --workers 8 --worker-path dist-bundle/evolve-league-worker.mjs \
  --seed-base 5000000 --validation-seed-base 6000000 \
  --validation-games 4000 --elite 4 --tournament 3 --sigma 1 \
  --min-win-rate 0.53
```

- `--generations` 是总代数；`--generations-limit` 是本次调用最多再跑几代。
- `--min-win-rate` 默认 0.55；`--workers 0` 时进程内串行评估。
- `--elite 0` 会关闭精英保留（不建议）。
- 多个对手用逗号分隔：`--opponents a.json,b.json`。
- `--series-opponents a.json,b.json` 指定验证/验收的系列对手；缺省等于 `--opponents`。训练/选择仍只用 `--opponents`，验收用 `--series-opponents`。
- `--fitness-mode average|series-min`：训练/选择的适应度口径，默认 `average`；r5 起用 `series-min`（见下）。
- 每个系列对手的局数 = `validationGames / 系列对手数`；要「每个对手 2000 局」，2 个对手传 `--validation-games 4000`，3 个传 6000。`--min-win-rate` 是逐对手门槛。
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

- 起点/对手：`data/bga/genome-outcome-2.json`（线上 `5bf8030e11bfb055`，旧文档记录对 v3 2000 局 55.47%）；训练 vs 5bf8 镜像，验收也在 2000 局 vs 5bf8，目标是产出相对 5bf8 仍显著更强的 genome（当时按旧文档 55.47% 估「对 v3 ~+11pp」，后来发现旧数不可复现，见下）。
- 配置：pop 32 × games 480 × 20 代，8 workers（一半 CPU），每 worker 1GB heap + 父进程 2GB（一半内存之内）；`--seed-base 1000000 --validation-seed-base 2000000 --validation-games 2000 --elite 4 --tournament 3 --sigma 1 --min-win-rate 0.53`；训练种子步长 240。
- 目的：降低选择噪声（σ≈2.6pp）、从更强基线起步、先看「本地 GA 能否继续推高 5bf8」；若 20 代后仍无显著提升，就不要继续在同一策略上砸局数，转去改搜索策略（更大变异/不同起点）或直接做 NN。
- 产物目录 af3 `~/seasons-ai/evolve-league/r2/`，日志 `r2.log`。
- **结果（2026-12-30 19:16 UTC+8，af3）**：20 代后 champion **`1eef8bd6801b25fa`**；独立验证 2000 局 vs 5bf8：**1128W/869L/3D/0F = 56.4%**（avgMargin 6.8205），base 49.9%，`minWinRate 0.53` → **accepted**（elapsed 4898s）。训练末代 bestFitness 0.64045（win 60.21%）、meanFitness 0.5701；训练 60.2% vs 验证 56.4%，仍有约 4pp 过拟合。
- **验收评估（当前引擎）**：vs v3 champion 2000 局（seed `r2-champ-vs-v3`）**1112W/888L = 55.6%**；vs random 500 局 **98.8%**（494W）、vs greedy 500 局 **94.8%**（474W），0 failures。
- **旧基线失效**：当前引擎重跑 5bf8 vs v3 champion = **49.9%**（seed `bga-out2-confirm`，996W/1000L/4D）与 **49.65%**（seed `r2-champ-vs-v3`，992W/1006L/2D）；2026-12-06 记录的 55.47% 是在旧引擎上测的（12-07 之后 policy 多次修复），已不可复现。故 r2 在当前引擎下是真实新最佳：对 v3 55.6%（比当前 5bf8 +5.95pp），对 5bf8 直测 56.4%。
- **上线**：2026-12-30 19:34 已按 12-19 授权更新 chushou（重新打包当前 engine.mjs + r2 genome，`npm test` 53/53，`sudo systemctl restart bgx-chushou`，日志确认 `1eef8bd6801b25fa`）。

### r3：从 r2 champion 对自身（2026-12-30 19:36 UTC+8 起，af3）

- 起点/对手 `~/seasons-ai/evolve-league/r2/champion.json`（`1eef8bd6801b25fa`），pop32×480 局×20 代，8 workers（1GB/worker + 父 2GB，一半 CPU/内存），`--seed-base 3000000 --validation-seed-base 4000000 --validation-games 2000 --min-win-rate 0.53`；产物 `~/seasons-ai/evolve-league/r3/`，日志 `r3.log`。
- **结果（2026-12-30 20:56 UTC+8）**：champion **`ca06179329be75c1`**；独立验证 2000 局 vs r2：**1070W/929L/1D/0F = 53.5%**（avgMargin 3.2695，base 2000 局 49.85%，`minWinRate 0.53` → accepted，elapsed 4829s）。
- **新系列规则复核（m01357）**：r2 腿用上述 2000 局（Wilson 下界 0.5131）；v3 腿用 `evaluate-series.mjs` 2000 局（seed 7000000）：**1177W/821L/2D/1F = 58.85%**（avgMargin 10.6355，Wilson 下界 0.5668，`minWinRate 0.53` 通过）。两个系列对手都 ≥53% 且 Wilson 下界 >0.5 → **r3 是合规的新系列版本**（v3 `e816` / r2 `1eef` / r3 `ca06`）。证据 `data/bga/eval-r3champ-vs-v3-2000.json`（af3 `~/seasons-ai/data/bga/`）。
- **上线**：2026-12-30 21:03 按 12-19 授权更新 chushou（重新打包 engine + r3 genome，`npm test` 53/53，重启日志 `ca06179329be75c1`）；备份 `.archive/chushou-seasons-20261230-r3/`。

### r4：从 r3 champion 对自身，验证覆盖 v3 + r2 + r3（2026-12-30 21:01 UTC+8 起，af3）

- 起点/对手 `~/seasons-ai/evolve-league/r3/champion.json`（`ca06179329be75c1`），训练对手 r3；系列验证 `data/evolve-v3/champion.json,evolve-league/r2/champion.json,evolve-league/r3/champion.json`（每个对手 2000 局，`--validation-games 6000`）。
- 配置：pop32×480 局×20 代，8 workers（1GB/worker + 父 2GB，一半 CPU/内存），`--seed-base 5000000 --validation-seed-base 6000000 --min-win-rate 0.53`；产物 `~/seasons-ai/evolve-league/r4/`，日志 `r4.log`。
- 规则：r4 候选必须对 v3/r2/r3 每个都 ≥53% 且 Wilson 下界 >0.5，且整体验证胜率高于起始基线，才写 `champion.json`。
- **结果（2026-12-30 22:33 UTC+8 完成，5516s）**：候选 `2ba19fe7c325451c` 系列验证 6000 局 **3213W/2777L/10D/1F = 53.55%**（整体低于基线 r3 的 54.82%）；逐对手：v3 **59.10%**（Wilson 0.5693，过）、r2 **52.35%**（Wilson 0.5016，<53% 未过）、r3 **49.20%**（Wilson 0.4701，<53% 未过）。**未接受**，champion 仍为 r3 `ca06179329be75c1`；训练末代 bestFitness 52.6% vs r3、独立 6000 局仅 49.2%，480 局/基因组的选择噪声仍大，突变+交叉未能突破 r3 局部峰；系列门槛按预期拦下退步候选。

## 2026-12-30 23:04 r5（series-min + 跨代累计）→ 已通过全系列验收并上线；r6 运行中

**结果（af3 23:04–01:31 CST，8875s）**：champion **`35b0508a95ab3909`**，独立验证 6000 局 **3353W/2637L/10D/1F = 55.88%**（avgMargin 6.3717，fitness 0.59069；base r3 6000 局 3168W/2818L/14D/1F = 52.80%、fitness 0.54715）；逐对手（各 2000 局）：v3 `e816f55f0506f071` **1174W/821L/5D/1F = 58.7%**（Wilson 0.5653）、r2 `1eef8bd6801b25fa` **1119W/879L/2D = 55.95%**（Wilson 0.5376）、r3 `ca06179329be75c1` **1060W/937L/3D = 53.0%**（Wilson 0.5081）——全部 ≥53% 且 Wilson 下界 >0.5 → **accepted**。训练末代 bestFitness 0.56842、mean 0.49502、championWinRate 0.56172（验证 55.88%，选择噪声较 r4 明显收敛）。evidence：af3 `~/seasons-ai/evolve-league/r5/{summary,champion}.json`，本地 `data/evolve-league-r5-{champion,summary}.json`（gitignored）。
- **上线**：2026-12-31 04:01 CST 按 12-19 授权重打包 chushou engine（当前源码，engine.mjs 448.1kb）+ r5 genome，备份旧 `engine.mjs`+`genome.json` 到 `.archive/chushou-seasons-20261231-r5/`；`npm test` **53/53**；`sudo systemctl restart bgx-chushou` 后日志 `四季 genome 已加载：35b0508a95ab3909`，四桌 waiting 恢复（`UHACNXQh`/`FAa1s7B0`/`3rYGyTOG`/`zegopei7`）。

## 2026-12-31 04:05 r6（起点 r5，系列 v3+r2+r3+r5，af3 运行中）

- 起点 `evolve-league/r5/champion.json`（`35b0508a95ab3909`）；训练/系列对手 = v3 + r2 + r3 + r5（每对手 640 局）；pop 24 × 2560 局 × 12 代、8 workers/1GB + 父 2GB；`--seed-base 9000000 --validation-seed-base 10000000 --validation-games 8000 --min-win-rate 0.53 --elite 4 --tournament 3 --sigma 1 --fitness-mode series-min`；产物 `~/seasons-ai/evolve-league/r6/`，日志 `r6.log`，预计约 3h（~07:00 CST 完成）。**下一班先查 `~/seasons-ai/evolve-league/r6/summary.json`**。
- **结果（af3 2026-12-31 04:05–07:19 CST，11857s；候选验证 elapsed 10991s）**：候选 **`3db0625578f0c65f`**，独立验证 8000 局 **4300W/3686L/14D/1F = 53.75%**（avgMargin 4.0985，fitness 0.55799；base r5 8000 局 4251W/3739L/10D/4F = 53.14%、fitness 0.55152）；逐对手：v3 `e816f55f0506f071` **59.3%**（Wilson 0.5713，过）、r2 `1eef8bd6801b25fa` **53.3%**（Wilson 0.5111，过）、r3 `ca06179329be75c1` **51.6%**（Wilson 0.4941，**未过**）、r5 `35b0508a95ab3909` **50.8%**（Wilson 0.4861，**未过**）→ **accepted=false**，champion 仍 r5 `35b0508a95ab3909`，chushou 不改。逐代 bestFitness 0.5218→0.5339(gen3)→0.5373(gen6，峰值)→0.5235(gen12)，mean 0.4606→0.4837(gen3)→0.4599(gen12)；训练末代 championWinRate 0.5436，验证候选整体 53.75% 仅比 r5 高 0.6pp，但对 r3/r5 两条腿低于 53% 门槛。

## 2026-12-30 23:04 r5（series-min + 跨代累计）

- 动机：r4（480 局/基因组单代选择、训练对手仅 r3）的候选训练末代 52.6% vs r3，但独立 6000 局只 49.2% vs r3；两个可攻击原因：(a) 选择口径只看整体 vs r3，与「对每个系列对手都 ≥53%」的验收不对齐；(b) 单代选择噪声大（winner's curse）。
- 改动：`evolve-league.ts` 新增 `fitnessMode`（`average` / `series-min`）与 `leagueFitnessOf`；`LeagueCheckpoint.evalHistory` 跨代累加每个 genome 的评估（games/wins/losses/draws/failures/marginSum/逐对手计数），排名用累计有效分；CLI `--fitness-mode`。`evolve-v3.ts` 导出 `regularizationPenalty`。测试新增 2 例（series-min 取最弱腿；跨代累计 + fitnessMode 落 checkpoint）。
- r5 配置（af3）：`--start evolve-league/r3/champion.json`（`ca06179329be75c1`）；训练/系列对手均为 `data/evolve-v3/champion.json,evolve-league/r2/champion.json,evolve-league/r3/champion.json`（v3/r2/r3）；pop 24 × 1920 局（每对手 640 局）× 12 代，8 workers/1GB + 父 2GB；seed-base 7000000（stride 960，不重叠）、validation-seed-base 8000000、`--validation-games 6000 --min-win-rate 0.53 --elite 4 --tournament 3 --sigma 1 --fitness-mode series-min`；产物 `~/seasons-ai/evolve-league/r5/`，日志 `r5.log`。
- 预计：每代约 10.5 min（r4 实测 ~73 games/s × 46,080 局/代），12 代 ≈ 2.1 h + 验证；2026-12-30 23:04 启动，约 01:30–02:00 完成，**下一班查看 `~/seasons-ai/evolve-league/r5/summary.json`**。
- 验收规则不变：候选须对 v3/r2/r3 每个 ≥53% 且 Wilson 下界 >0.5、聚合 ≥53% 且高于 base；通过才写 champion.json（届时再按 12-19 授权评估是否更新 chushou）。

## 当前线上基线（2026-12-31 04:01 起）

chushou 线上 `genome.json` = r5 champion **`35b0508a95ab3909`**；`engine.mjs` 已用当前 `bgx-seasons-ai` 重新打包。当前系列 = v3 `e816f55f0506f071` + r2 `1eef8bd6801b25fa` + r3 `ca06179329be75c1` + r5 `35b0508a95ab3909`。按 2026-12-19 授权，想再次更新 chushou 必须对 r5 独立验证更强，且按 m01357 新规则通过全系列验收。

```bash
pnpm exec tsx --tsconfig tsconfig.runtime.json scripts/evaluate-v3.ts \
  --genome <new-genome.json> \
  --opponent data/evolve-league-r3-champion.json \
  --games 2000 --seed <seed> --out data/bga/eval-<name>.json
```
（或直接用 `scripts/evaluate-series.ts --series <v3>,<r2>,<r3> --games-per-opponent 2000` 做逐对手系列验收。）

## 历史基线（2026-12-06–12-30）

2026-12-06 上线 chushou 的 5bf8（`data/bga/genome-outcome-2.json`，id `5bf8030e11bfb055`）当时记录对 v3 champion 2000 局 55.47%；2026-12-30 用当前引擎复测为 49.9%（seed `bga-out2-confirm`，996W/1000L/4D）与 49.65%（seed `r2-champ-vs-v3`，992W/1006L/2D）。该旧数已过期，之后不要再拿它当基线。
