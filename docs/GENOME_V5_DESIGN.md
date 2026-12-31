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
- 测试：`test/schema5.test.ts`（7 例）、`test/genome-v5.test.ts`（5 例）；
  `pnpm test` 全仓 **38 文件 / 189 tests 全过**（2026-12-31）。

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
