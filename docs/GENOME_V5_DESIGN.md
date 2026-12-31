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
  `test/evolve-v5.test.ts`（9 例）；`pnpm test` 全仓 **39 文件 / 198 tests 全过**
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
