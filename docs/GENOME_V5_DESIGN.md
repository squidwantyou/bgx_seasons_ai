# Genome v5 设计：精简先验 + 骰子软编码

> 2026-12-31。按主人 12:38 的指示：
> 1. `EV(c)` 简化为 `cards[id].value + CTX(c)`；
> 2. 骰子奖励改成软编码基因，提高抽牌与唤能权重；
> 3. 去掉无用参数，精简代码。
>
> 本次只改**先验（heuristic）基因层**：v3 / v4 保留用于对照与回滚，
> **v5 暂时没有 planner**（v4 的 planner 仍包着 v3 prior）。线上 chushou 未改动。

## 1. 基因表：1435 个（v3 是 2699）

| 组 | 数量 | 说明 |
|---|---:|---|
| `weights` | 6 | `crystal/energy/gauge/hand/tempo/badge` |
| `actions` | 13 | v3 的 16 个去掉 3 个 EV 相关常数 |
| `dice` | 6 | 新增：`summon/summonHandBonus/crystals/card/transmute/element` |
| `cards.value` | 50 | 现在就是整张牌的基础价值（不再只是残差） |
| `cards.activation` | 50 | 激活残差 |
| `elements` | 4 | transmute 元素偏好 |
| `thresholds` | 4 | `minSummonScore/endTurnBias/saveEnergyMonth/saveEnergyReserve` |
| `timeBias` | 12 | 全局季节偏置 |
| `cardTime` | 50×12 = 600 | 牌 × 季节 |
| `macro` | 9×2×5 = 90 | 动作组 × 自己/对手 × 5 特征 |
| `pairSynergy` | 50×4 = 200 | 牌牌协同 |
| `pairCounter` | 50×4×2 = 400 | 牌牌克制 |
| **合计** | **1435** | 全部在标准池对局中生效 |

相对 v3 的变化（2699 → 1435）：

- 删除 `weights.cardPoints`、`weights.risk`（2）。
- 删除 `actions.activationPresenceValue`、`actions.gaugeCardValue`、
  `actions.reserveSlotValue`（3）。
- 删除 `cards[].draft`（95）与 `draftPrior` 开关 / legacy 轮抽分支；
  轮抽固定叠加内置 BGA 赢家先验。
- 只保留标准池 50 张基础牌，删除非基础卡（id 51–94、222）的
  `value/activation/cardTime/pairSynergy/pairCounter`：45 × 26 = 1170。
- 新增 6 个骰子基因。

净变化：`2699 - (2 + 3 + 95 + 1170) + 6 = 1435`。

**限制**：v5 的卡片级基因只覆盖标准池 50 张；如果换扩展池/自定义卡池，
非基础卡没有可学习数值（当前会按 0 处理）。线上 chushou 和 A2 都用标准池。

## 2. 打分变化

### EV 与轮抽

```text
EV(c)      = cards[id].value + CTX(c)
CTX(c)     = timeBias[season] + cardTime[id][season] + PAIR(id)
DRAFT(c)   = EV(c) - cardCost(c) * actions.draftCostPenalty
             + 固定 BGA 赢家先验 draftCardScore(id)
```

- `summon`、`resolve-choice`（uid 选择）、`draft-pick`、`organize` 都走这个 EV。
- `activate` 的公式没变：它原本就用自己的 `amount/crystals/cost` 与
  `cards[id].activation`，不依赖旧 EV 的静态度量。
- `cards.value` 的边界从 `[-10, 10]` 放宽到 `[-20, 20]`，以容纳折进来的旧 EV
  静态值（r5 折出的最大值为 12.15）。

### 骰子

`draft-dice` 的奖励全部改走 `base.dice`：

```text
summon   : dice.summon + (hand > 0 ? dice.summonHandBonus : 0)
crystals : rewards.crystals * dice.crystals
card     : dice.card
transmute: dice.transmute
element  : rewards[element] * dice.element   （每个元素）
最后加 macro.choice
```

| 基因 | 旧行为（v3 硬编码） | v5 默认 | 备注 |
|---|---:|---:|---|
| `dice.summon` | 无手牌 0.8 | 1.2 | 唤能 = 骰面星标，结算给召唤等级 +1 |
| `dice.summonHandBonus` | 有手牌时总共 2.2 | 1.8 | 有手牌时 1.2+1.8=3.0 |
| `dice.card` | 0.8 | 1.6 | 提高抽牌 |
| `dice.crystals` | `weights.crystal`（r5 ≈ 1.023） | 1.0 | v3→v5 热启动时映射旧值 |
| `dice.transmute` | 1.4 | 1.4 | 不变 |
| `dice.element` | 1.2 | 1.2 | 不变 |

## 3. 代码与验证

- `src/policy/schema5.ts`：1435 基因注册表、normalize、canonical、id。
- `src/policy/features-v5.ts`：EV/DRAFT/各动作打分、骰子基因。
- `src/policy/heuristic-v5.ts`：argmax + tie-break。
- `src/policy/scoring-common.ts`：v3 / v5 共用的季节、宏观、牌牌上下文；
  v3 的打分行为已用 `test/zero-interaction.test.ts` 重新验证不变。
- `src/policy/migrate-v5.ts` + `scripts/migrate-v5.ts`：v3 → v5 热启动。
  把旧 EV 的静态部分折进 `cards.value`，旧 `weights.crystal` 映射到
  `dice.crystals`；因此除骰子外，v5 与 v3 的候选分数逐项一致。
- `src/evo/evaluate.ts` 的 `evaluateGenomeV5` + `scripts/evaluate-v5.ts`：
  公平（view-only）评估。
- `src/chushou/engine-entry.ts`：支持 `schema: 5` 的普通策略路径（尚未打包/部署）。
- 测试：`test/schema5.test.ts`（7 例）、`test/genome-v5.test.ts`（5 例）、
  `test/evolve-v5.test.ts`（10 例）；`pnpm test` 全仓 **39 文件 / 199 tests 全过**
  （2026-12-31）。

热启动对拍（`genomeV5FromV3`）：

- v3 默认 genome → v5：同一条对局里非骰子候选逐项分数一致（测试覆盖）；
- r5 → v5 临时对拍：1 局、1292 个非骰子候选，0 个分数差；
- 等价的“旧骰子权重”v5 与 r5 对打 48 局 / 100 局均为 **50-50**
  （两者行为一致，镜像结果）。

## 4. 骰子权重公平测试（重要）

热启动自 r5，其余基因完全相同，只改骰子基因；对 r5，seedBase 670000，
每个变体 600 局（0 failures）：

| 变体 | 胜-负-平 | 胜率 | avgMargin |
|---|---|---:|---:|
| `dice.card` 0.8→1.6（仅抽牌） | 300-300-0 | **50.00%** | 0 |
| `dice.summon` 0.8/2.2→1.2/3.0（仅唤能） | 271-328-1 | **45.17%** | -4.53 |
| 两个都提高（即当前 v5 默认） | 271-328-1 | **45.17%** | -4.53 |

解读：

- 在当前 r5 热启动里，**提高抽牌权重对胜负中性**；
- **提高唤能权重会掉约 5 个百分点**（600 局，Wilson 下界约 41%）；
- 唤能基因（`rewards.summon`）会加召唤等级；旧 r5 的 0.8/2.2 显然更平衡。

当前 `DEFAULT_DICE` 仍按主人指示保留“提高后的值”（作为进化起点）；
若目标是让热启动直接不弱于 r5，应把 `dice.summon` 调回
`0.8`、`dice.summonHandBonus` 调到 `1.4`（即旧行为）。
小样本（48/100 局）波动很大；本表只采用 600 局结果。

## 5. 当前状态与下一步

- 没有部署 v5，也没有替换 chushou；线上仍 r5 `35b0508a95ab3909`。
- v4 planner 仍包着 v3 prior；v5 只有先验。若要把 v5 也做成 prior+planner，
  需要下一轮新增 planner 层（schema/进化脚本也要相应扩展）。
- 接下来要做的实验：决定唤能默认值（保留提高 / 调回），然后在 view-only
  口径下进化 v5 的 `cards.value`、`macro`、`cardTime`、`dice` 等基因，
  再与 r5 / r6 / v3 做大样本对比。

复现命令：

```bash
pnpm migrate:v5 -- --from data/evolve-league-r5-champion.json \
  --out data/evolve-v5/start.json
pnpm evaluate:v5 -- --genome data/evolve-v5/start.json --pairs 300 \
  --seed-base 670000 --opponent r5=data/evolve-league-r5-champion.json
```

## 6. 澳门分作为 card value 初始值（2026-12-31）

- 来源：`全卡卡表（含澳门分）.xls`，sheet `全卡卡表`，列 `澳门分`，`基础` 50 行；
  本地副本 `/home/squid/DSH_workspace/card-table/card-table.xls`。
- 50 张基础牌按 **printed id 1–50** 全部对应上，没有缺牌；少量中英文译名差异
  （例如 id 44 Necrotic Kriss=噬魂匕首、id 49 Sid Nightshade / 本仓库 Sid Nightshare），
  但 id 一一对应。原始分在 `data/evolve-v5/macau-scores.json`。
- **强弱顺序完全按澳门分，不做混合、平滑、反转。** 只做一个保持排序的线性缩放，
  把澳门分对齐到旧 v5 热启动 `cards.value` 的均值/标准差（均值 2.893767，
  标准差 2.882578）：

```text
scaled = 2.893767 + 2.882578 * (macau - 276.76) / 845.1707
```

  缩放后范围 -0.8708 ~ 10.4355（澳门分原范围 -827 ~ 2488）。
- 两个起点（都带这个 card value 初始化，其余基因组沿用 r5 热启动）：
  - `data/evolve-v5/start-macau-current-dice.json`，id `02dd49b71a637f3c`
    （起点 B 的 current dice：抽牌 1.6、唤能 1.2+1.8）
  - `data/evolve-v5/start-macau-old-dice.json`，id `2bb4ed717db127ba`
    （起点 B 的 old dice：抽牌 0.8、唤能 0.8+1.4）
- 初始对 r5（300 局，seedBase 680000）：current-dice 35.0%，old-dice 39.0%。
  这是因为其余基因仍是 r5 的旧标定；换成澳门分的 card value 排序后需要重新适应，
  不代表澳门分排序有问题。pilot 的 r6 验证基线（二者中较好者）为 38.5%。

## 7. v5 联赛 GA + 代表对局预筛（本地 pilot-1）

> 注：本节记录 **pilot-1**，其接受门是“代表对局全部赢下”；2026-12-31 14:54 主人放宽为
> “代表对局终局得分之和高于突变前”，当前实现与 pilot-2 见 §9。

实现：

- `src/evo/evolve-v5.ts` + `scripts/evolve-v5.ts`（`pnpm evolve:v5`）：
  全 1435 基因；起点 B 的双起点同时进初始种群；训练 r5+r6、验证 r6；
  series-min + 0.005×avgMargin + 正则化；跨代累计评估；精英 4 / 锦标赛 3 /
  45-45-10 均匀交叉 / 分组三角变异；整数阈值改成 ±1 步长。
- 每个 genome 都用同一批 seed 的**逐局结果**做统计（与 `evaluateGenomeV5` 完全一致，
  单测验证），这样能拿到当轮 champion 的具体败局。
- 代表对局：每轮结束后取当前 champion 的**真正败局**，优先挑当轮其他 genome
  已经赢过的那些（按对方排名从高到低、再按分差从小到大），最多 3 个；
  如果不够再补 champion 的其他败局/和局/最接近胜局。
- 预筛：下一代每个 crossover+mutation 子代必须在 3 个代表对局上**全部赢**，
  才允许进入下一代；失败就丢弃并重新生成，最多 80 次，仍无通过则兜底取预筛
  胜场最多的候选。精英保留不预筛。

**为什么不是“champion 的全部败局”**：先把 3 个最接近败局当代表对局做了可行性
测试：100 个全量突变、100 个 crossover+mutation 全部 3/3 通过率是 0；
每次只动 1/3/5/10 个基因、各 120 次，全通过率也全为 0（甚至赢下其中任意一局
都很罕见）。直接要求“突变必须赢下随机败局”会让 screening 永远靠兜底。
改成“champion 败局中已被当前种群赢过的那些”后，探针的 3/3 通过率为 10/120；
pilot 实际 screening：25 次 6 过、14 次 6 过、61 次 6 过，**兜底 0 次**。

本地 pilot 配置：pop 10、160 局/基因组（r5/r6 各 80）、4 代、seedBase 11,000,000 /
验证 12,000,000、验证对手仅 r6、验证 600 局、hardSeedCount=3、attempts=80。

结果（`data/evolve-v5/pilot-1/`）：

| 项 | 数据 |
|---|---|
| 初始最好起点（old-dice，id `2bb4ed71...`）对 r6 | 231W-369L = **38.5%** |
| 最终代最佳 `c60f6c78e3cafad0` 对 r6（600 局） | 229W-370L-1D = **38.17%**，avgMargin -12.22 |
| 验收 | `accepted=false`（未达 53% / Wilson 下界） |
| 最终代最佳对 r5（另跑 300 局，seedBase 690000） | 124W-174L-2D-1F = **41.33%** |
| 四代训练整体胜率（r5+r6，160 局/代） | 38.75% / 45.63% / 37.5% / 33.75% |
| 四代 bestFitness（累计 effective） | 0.292 / 0.418 / 0.355 / 0.316 |
| screening（跨 3 次换代） | 尝试 100 次，通过 18 次，兜底 0 次 |

观察：

- 预筛机制本身工作：通过率约 18%，没有靠兜底；所以“突变必须赢代表对局”这一关
  在“代表对局是 champion 败局且已被别人赢过”的口径下是可执行的。
- 但 160 局/基因组（r5/r6 各 80）噪声太大；第 2 代训练胜率曾到 45.6%，
  最终验证反而低于基线。这个 pilot 不能判断强弱，只能验证工程链路。
- 这次 pilot 只保存了最终代最佳；**中间代 champion 当时未落盘**（已补上
  每代 `champions/generation-N.json`，下次可回看）。要判断“第 2 代是不是更好的
  champion”需要更大样本重跑。

**当前状态**：未部署；线上仍是 r5 `35b0508a95ab3909`；v5 仍只有先验（没有 planner）。

## 8. 下一步建议（pilot-1 后；部分已被 §9 取代）

1. 先决定一个可能影响很大的点：代表对局是否就按这次口径（champion 败局中，
   已被当前种群赢过的），还是坚持“全部 champion 败局”。后者目前是 0 通过率。
2. 把训练局数从 160/160 提到至少 400–640 局/对手/基因组，并跑更多代；
   否则无法区分 45.6% 这种波动和真实提升。可继续本地或者用 af3 夜间并行。
3. 需要补：每代 champion 落盘（已加）、checkpoint/resume、worker 并行。
4. 若这条先验路线能看到稳定提升，再把它包进 v4/v5 planner；目前 v5 还没有搜索层。

## 9. 放宽突变接受条件（2026-12-31 14:54）与 pilot-2

> 注：本节是 15:30 之前的 crossover + 得分门版本；15:30 起主人改为“只突变、不杂交、每次只改一个基因”，当前实现与 af3 长跑见 §10。

主人指示：不再要求赢下失败对局，只要子代的终局分数比突变前高就接受。

实现（`src/evo/evolve-v5.ts`）：

- 每个槽位先由两个父本 crossover 得到 `preMutation`；然后反复对它做 mutation（最多 80 次）。
- 子代在 3 个代表对局上的**自己的终局得分之和**（`result.scores[focusSeat]` 求和）
  高于 `preMutation` 的同一指标，才接收；不再看胜负，也不看分差。
- 失败继续尝试别的 mutation；80 次仍无通过则取 `delta` 最大者兜底。
- 代表对局口径仍沿用 §7（champion 当轮败局、优先已被其他 genome 赢过的）；
  `preMutation` 是 crossover 子代（即“突变前”的定义）。
- 其他 GA 设置不变：pop 10 / 160 局/基因组 / 4 代 / r5+r6 训练 / r6 验证 600 局 /
  hardSeedCount=3 / attempts=80 / seedBase 11M、验证 12M。

pilot-2 结果（`data/evolve-v5/pilot-2/`）：

| 项 | 数据 |
|---|---|
| 初始最好起点（old-dice）对 r6 | 231W-369L = **38.5%** |
| 最终代最佳 `ddb0f6d3a634dfd1` 对 r6 | 214W-386L = **35.67%**，avgMargin -13.75 |
| 最终最佳另对 r5（300 局，seedBase 690000） | 122W-176L-2D = **40.67%**，0 failures |
| 验收 | `accepted=false` |
| 四代训练整体胜率（r5+r6） | 38.75% / 44.38% / 36.88% / 34.38% |
| 四代 bestFitness | 0.292 / 0.388 / 0.350 / 0.317 |
| screening（3 次换代） | 141 次 5 过 1 兜底；55 次 6 过；20 次 6 过；合计 **216 次 17 过 1 兜底** |

对照 pilot-1（旧“全赢”门）：screening 100 次 18 过 0 兜底；最终对 r6 38.17%，
对 r5 41.33%。新“得分高于突变前”的门在这个实现下通过率反而更低
（17/216 vs 18/100），而且最终验证也低于 pilot-1。

原因/注意：

- `preMutation` 是 crossover 子代，已经是两个精英的重组；随机 mutation 通常改变
  约 68 个基因，其终局得分和经常比这个重组子代低，所以“比突变前高”并不自动宽松。
- 如果希望更宽松，可以调整：比较对象（preMutation / 父本 / champion）、
  指标（自己分数 / 分差 / 每局是否至少一局更高）、严格度（> vs >=）、
  代表对局数（1 个还是 3 个）、或 mutation 幅度（当前整基因组 ~68 基因）。
- pilot-2 也再次说明 160 局/基因组太小：第 2 代训练 44.38% 但最终验证 35.67%。
  下一轮应先把每对手局数加到 400–640，再谈接受门。

当前 `pilot-2` 的四代冠军都在 `champions/generation-0..3.json`；冠军
`ddb0f6d3a634dfd1` 从第 2 代起一直是同一个，说明后期没有找到更好的。

## 10. mutation-only / 单基因 / 终局得分门（2026-12-31 15:30 起）

主人 15:24 决定：① 只用 mutation，不做 crossover；② 仍以终局分数更高为接受判定；
③ 每次只改一个基因；④ 增加迭代次数、减少每代内部对局数；训练放 62GB 内存的 af3。

### 实现（AI 仓 `5c7a485`）

- `mutateOneGeneV5`：按 `GENE_SPECS` 的 per-gene `mutationProbability` 加权选一个基因，
  用它自己的 sigma/边界 mutate，整数阈值仍 ±1；若被取整夹回原值则重试，保证确实改了 1 个基因。
- `withScreen`：每槽位只做一次 tournament 选父本，**没有 crossover**；
  “突变前”就是这个父本；子代产 `scoreOnBank(parent)` 作为基线，然后反复单基因突变
  （最多 `hardSeedAttempts` 次），子代在代表对局上的**自己终局得分之和**严格 > 父本才接收；
  失败继续换 mutation，用尽则取 delta 最大者兜底。候选去重（`id` 不能是父本或已入种群）。
- 初始种群、补齐循环、fallback 循环全部改成 `mutateOneGeneV5`（不再用 `mutateGenomeV5`）。
- GA 的 RNG seed 加上 `trainSeedBase`（`evolve-v5:init:<base>:...` / `evolve-v5:<base>:<gen>`），
  多个 seed 的运行互不共享随机流。
- `pnpm build:v5-ga`（`scripts/build-v5-ga.ts`，esbuild）→ `dist-bundle/evolve-v5.mjs`，
  给没有 node_modules 的远程机直接 `node` 跑。

### af3 长跑配置（15:31 启动，8 个独立 seed）

- 机器：af3，16 vCPU / 62GB，Node `/home/qyfu2/node-v22.23.5-linux-x64/bin/node`。
- 每个 seed：`--population 10 --games 32 --generations 30 --hard-seed-count 3
  --hard-seed-attempts 200 --seed-base <13M/15M/17M/19M/21M/23M/25M/27M>
  --validation-seed-base 30000000 --validation-games 600`。
- 训练对手 r5+r6（各 16 局/基因组），验证只 r6（600 局）；起点为两个澳门分起点（B）；
  精英 4 / tournament 3 / sigma 1 / series-min；未开 worker 并行、无 checkpoint。
- 验证 seedBase 全部共用 30,000,000，8 个 seed 的 champion 在同一批 600 局上比较。

### 单基因门的一个实测问题

本机对 old-dice 起点、r6、3 个固定对局（seed 11000000/11000001/11000002，focusSeat 0）
做 200 次单基因突变：**195 次 delta 恰为 0，5 次为正，0 次为负**（基准 3 局全胜、得分和 310）。
说明单基因改动通常不改变这几个对局的结果，“严格更高”会把它们全部拒掉；
这与其说是门在筛强弱，不如说是只有极少数“碰到关键基因”的突变能过。
因此多 seed 中常见 0 通过 + 6 兜底（如 19m 第 1 代 1200 次 0 过、6 兜底），
通过率约 0.5%/次。种群仍靠 32 局训练适应度做选择，所以长跑本身照常推进。

### af3 8 个 seed 的结果（30 代 / 32 局/基因组）

起点 old-dice、验证 r6 600 局（seedBase 30,000,000）基线为 240W-358L-2D = **40.0%**；
8 个 seed 的最终 champion 全部 `accepted=false`：

| seed | champion | 对 r6 验证（600 局） | avgMargin | 预筛 尝试/过/兜底 | 训练最高 bestFitness |
|---|---|---|---:|---|---:|
| 13m | `3eea0b3ddaa1a2c0` | 216-383-1 = 36.00% | -16.52 | 19023/113/61 | 0.588（第 11 代） |
| 15m | `5a9b356c6d7f6d8b` | 241-358-1 = 40.17% | -11.20 | 13958/140/34 | 0.495（第 27 代） |
| 17m | `73b4f2c0d7cbcfc8` | 232-366-2 = 38.67% | -12.75 | 17838/117/57 | 0.687（第 15 代） |
| 19m | `529881294f5c0fdc` | 252-348-0 = 42.00% | -11.64 | 14795/133/41 | 0.831（第 4 代） |
| 21m | `38b0f5226c786ee4` | 239-361-0 = 39.83% | -13.54 | 13917/146/28 | 0.598（第 8 代） |
| 23m | `01f774e1319ab135` | 217-381-2 = 36.17% | -15.92 | 15368/136/38 | 0.522（第 18 代） |
| 25m | `56cf3f646faaa655` | 240-360-0 = 40.00% | -11.38 | 13017/146/28 | 0.736（第 5 代） |
| 27m | `c272029d8eca151b` | 226-373-1 = 37.67% | -14.36 | 12727/148/26 | 0.662（第 29 代） |

合计：8 个 champion 的验证胜率平均 **38.81%**，低于基线 40.0%；最高的 19m 42.0%
也在噪声范围内（Wilson 下界约 38.1%）。预筛合计 **120,643 次尝试 / 1,079 次通过 /
313 次兜底**（通过率 0.89%；6 槽位×29 代×8 seed = 1,392 个子代中 22.5% 靠兜底）。
训练中的 champion 胜率波动极大（例如 19m 第 4 代 75.0%、27m 第 4 代 6.25%），
最高的 bestFitness 出现在早期代，之后回落到 0.32–0.59。

对最佳候选 19m 另做公平复核（与基线同 seedBase 700000，各对 r5/r6 300 局）：

| genome | 对 r5 | 对 r6 |
|---|---:|---:|
| 19m `529881294f5c0fdc` | 108-191-1 = 36.00% | 108-192-0 = 36.00% |
| old-dice 基线 `2bb4ed717db127ba` | 109-188-3 = 36.33% | 103-195-2 = 34.33% |

即 19m 候选在新鲜 seed 上基本与起点持平（总 36.0% vs 35.3%），
30M 验证集上的 42% 是训练选择/小样本的偶然，不是真实提升。

**结论**：mutation-only + 单基因 + 32 局训练的这个配置，30 代 × 8 seed 没有
产生超过基线的基因组。原因不是 GA 没在跑（每代 champion 都在变，训练适应度也大幅波动），
而是每基因组 32 局（每对手 16 局）噪声太大，选择压倒性地在拟合当轮种子；
同时单基因严格得分门的通过率只有 ~0.9%，且通过是否代表真实改进也很弱。
下一步应先加训练局数（至少 300–600 局/基因组）或固定更大验证集评估，再决定是否保留
代表对局门；可以用 af3 夜间继续。

## 11. 加大训练局数到 320 局/基因组（2026-12-31 23:03 启动，af3 8 seed）

按 §10 的诊断，本轮只改「每基因组的训练局数」与验证样本量，其余口径保持不变
（mutation-only、每次只改 1 个基因、代表对局终局得分严格更高门、pop10、精英 4、
tournament 3、sigma 1、series-min、训练对手 r5+r6、起点仍为两个澳门分起点）。

| 参数 | §10（8 seed） | 本轮（8 seed） |
|---|---:|---:|
| 每基因组训练局数 | 32（r5/r6 各 16） | **320**（r5/r6 各 160） |
| 代数 | 30 | 16 |
| 训练 seedBase | 13M..27M（步长 2M） | **31M..45M**（步长 2M） |
| 验证 | 仅 r6，600 局，seedBase 30M | **r5+r6 各 1200 局（共 2400）**，seedBase 60M |

- seed 不重叠：校验要求 `seedBase + generations*seedStride < validationSeedBase`；
  本轮 stride=160、16 代 → 最大 45,002,560 < 60,000,000。
- 启动：af3，8 个独立单进程（16 vCPU 的一半），`--max-old-space-size=1024`；脚本
  `~/seasons-ai/data/evolve-v5/launch-pow320.sh`，日志 `~/seasons-ai/data/evolve-v5/pow-<seed>m.log`，
  产物在 `~/seasons-ai/data/evolve-v5/pow-<seed>m/`（`summary.json`、`best.json`、`champion.json`、
  `metrics.jsonl`、`champions/`）。
- 验收口径不变：逐验证对手 winRate ≥ 0.53、Wilson 下界 > 0.5、整体 ≥0.53 且高于 baseline。
  v5 起点目前对 r5/r6 只有约 35–40%，预计本轮仍是诊断性结果，不改变 chushou
  （线上仍 r5 `35b0508a95ab3909`）。
- 动机：§10 的 32 局/基因组下，单基因突变在代表对局上 195/200 次 delta=0，
  选择在拟合当轮种子；本轮把每个基因组的训练信号放大 10 倍，并把验证从 600 局扩到 2400 局。
- 状态：**已完成，全部 accepted=false**（结果见 §12）。

## 12. 320 局/基因组 8-seed 结果（2027-01-01 01:30–01:54 CST 收齐）

8 个 seed 全部正常跑完（`elapsedSec` 8873–10313，约 2.5–2.9 小时），
全部 `accepted=false`。验证在公共 seedBase 60,000,000、r5+r6 各 1200 局（共 2400）上做，
基线为 old-dice 澳门分起点 `2bb4ed717db127ba`。基线：**966W-1433L-1D = 40.25%**
（avgMargin -10.804，fitness 0.34848）。

| 训练 seed | candidate | 验证 2400 局 | 对 r5 1200 | 对 r6 1200 | avgMargin | elapsed |
|---|---|---|---:|---:|---:|---:|
| 31m | `ea83f3dfe4bc7547` | 965-1432-3 = 40.21% | 39.83% | 40.58% | -11.536 | 9303s |
| 33m | `8583244d857e0f09` | 959-1439-2 = 39.96% | 39.50% | 40.42% | -10.287 | 10313s |
| 35m | `c906f0af9e960bf3` | 963-1434-3 = 40.12% | 40.00% | 40.25% | -11.022 | 8942s |
| 37m | `6075d62a09aa9b82` | 978-1418-4 = 40.75% | 40.92% | 40.58% | -10.322 | 8956s |
| 39m | `3fe857cebcac8690` | 942-1456-2 = 39.25% | 39.42% | 39.08% | -13.075 | 9273s |
| 41m | `e4de192cff7e9792` | 961-1434-5 = 40.04% | 40.00% | 40.08% | -11.046 | 8873s |
| 43m | `d36be166a6e10438` | 962-1437-1 = 40.08% | 39.75% | 40.42% | -10.691 | 9169s |
| 45m | `7a88ac51544480ae` | 967-1430-3 = 40.29% | 40.08% | 40.50% | -11.010 | 9336s |

- **均值 40.09% 低于基线 40.25%**；最高的 37m 40.75% 也只比基线高 0.5pp
  （2400 局、约 600 个唯一 seed，二项 SE 约 2pp），且远低于 53% / Wilson 下界门槛。
  0 failures。
- 预筛合计 **55,533 次尝试 / 584 次通过 / 136 次兜底**（通过率 1.05%；
  8 seed × 15 次换代 × 6 子代 = 720 个子代里 18.9% 靠兜底）。
- 验收口径也不满足：每个 seed 的两个对手 winRate 都在 39–41%，Wilson 下界约 0.37–0.38。

### 训练局数 ×10 仍不工作的原因（本轮诊断）

1. **「320 局」实际只有 80 个独立随机世界**。`playGamesV5` 里
   `pairs = ceil(games / (2 * opponents.length))`，同一 seed 会被 2 个对手 × 2 个座位
   各打一遍，所以 `games=320` 只覆盖 `seedBase + 0..79` 共 80 个 seed
   （`seedStride` 160 还跳过了一半 seed）。同一 genome 在不同代（不重叠 seed 块）上的
   `freshScore` 实测**块间标准差约 3.5pp、中位极差 7.3pp**（14 个「同 genome ≥3 块」
   的组；320 局二项噪声只有 2.7pp）。例如 31m 的 `ea83f3df…` 在第 14–16 代分别为
   43.75% / 36.88% / 33.13%；33m 的 `2faa9399…` 在第 1/2/4/5 代为
   38.75% / 34.06% / 29.06% / 30.00%。跨代累计只对留在种群里的精英有效，
   新突变体仍要在 80 个世界上参与排名。
2. **起点本身弱约 10pp**。old-dice 澳门分起点对 r5/r6 只有 40.25%；
   而 §3/§4 的 r5 热启动（v5 等价 r5，old dice）对 r5 是 50%。也就是说
   单基因 GA 要从 Macau 分起点**先补回约 10pp** 才回到 r5 水平，再谈超过 53%。
3. **单基因 + 严格得分门的通过率 1.05%**，通过与否由 3 个固定代表对局决定；
   这与「哪些基因真的影响这几局」绑定，不保证对应整体胜率。16 代 × 10 pop 的预算下
   没有看到任何真实增益。

**结论**：v5 的 mutation-only GA 在 32 局与 320 局/基因组两档都未超过基线；
继续加大局数只能缩小选择噪声，不能解决「Macau 起点低 10pp + 单基因门」的结构问题。
未部署，线上 chushou 仍 r5 `35b0508a95ab3909`。下一步若要继续 v5 路线，应先把
有效 seed 数（而不是名义局数）做上去、并评估是否从 r5 热启动（或把 Macau 分只当
先验/正则）以及门的作用；否则应把资源投回唯一显示过「明显更强」的 v4 planner
的 view-only 验证（见 `docs/GENOME_V4_DESIGN.md` §6）。
