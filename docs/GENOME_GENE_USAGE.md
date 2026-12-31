# 基因 → 决策用法全表（v3 prior + v4 planner）

> 2026-12-31。对应代码：`src/policy/features-v3.ts`、`src/policy/heuristic-v3.ts`、
> `src/policy/planner-v4.ts`、`src/policy/schema3.ts`、`src/policy/schema4.ts`。
> **2026-12-31 12:58 注**：本文是 v3/v4 的用法。v5 已按主人指示精简为
> 1435 个基因（EV = `cards.value + CTX`，骰子软编码），见
> [`GENOME_V5_DESIGN.md`](GENOME_V5_DESIGN.md)。
> 所有打分都只使用**公开 view**（v3）；v4 的 planner 在线上只能使用
> `src/policy/view-state.ts` 重建出来的猜测状态（等价的 view-only），否则回退 v3。

## 0. 决策流程

1. `generateCandidates(view, seat)` 生成当前合法动作候选。
2. `HeuristicPolicyV3` 对每个候选算分：`scoreActionV3(...)`。
3. 策略层再加两处修正：
   - `summon` 且 score < `thresholds.minSummonScore` → score −= 1000（近似否决）；
   - `end-turn` → score += `thresholds.endTurnBias`。
4. 取最高分；若并列（差 ≤ 1e-9），用当前决策 RNG 在并列项里均匀随机选一个。
5. v4：套一层 `PlannerPolicyV4`。只有 `phase === 'play'`、候选数 > 1、月份在
   `[planner.minMonth, planner.maxMonth]` 内才进入搜索；先按上面的 v3 分数排序，只对前
   `candidateLimit` 个动作做整局 rollout，按终局分差选；其余情况直接用 v3 决策。

## 1. 记号

- 卡牌 `c`，卡 id `id = c.printedId ?? c.i`。
- `est(c)` = 引擎静态估算（`src/policy/features.ts` 的 `estimateCard`）：
  - `points` = 卡面分
  - `crystals` = `effect.crystals` + 各 activation ability 的 `crystals`
  - `energy` = `effect.energy` + `kind === 'energy'` 的 ability 的 `amount`
  - `draw` = `effect.draw`
  - `activations` = `kind === 'activation_ability'` 的 ability 个数（出现次数，不结算）
  - `reserveSlots` = `kind === 'reserve_slot'` 的 ability 个数
  - `gauge` = `effect.type === 'summon_gauge'` 的 `amount`
  - `cost` = 四元素费用之和（灵活费用取 `costFlexible.min`）
- 赛季 `s = clamp(floor(month / 3), 0, 11)`（共 12 季）。
- 状态宏观特征 `M(self/opp, feature)`（5 个，全部公开）：
  - `magicItems` = `min(场上 magic_item 数, 5) / 5`
  - `familiars` = `min(场上 familiar 数, 5) / 5`
  - `crystals` = `min(crystals, 50) / 50`
  - `gauge` = `min(gauge, 15) / 15`
  - `hand` = `min(handCount, 9) / 9`
- 宏观组 `G` ∈ `{draft_magic, draft_familiar, summon_magic, summon_familiar, activate,
  transmute, badge, endTurn, choice}`；每个组 `self`、`opp` 各 5 个基因：
  `macro(G, side, feature)`。
- 宏观分 `MAC(G) = Σ_f [ macro(G,self,f) * M(self,f) + macro(G,opp,f) * M(opp,f) ]`。
  注意：**只依赖当前局面和 G，不依赖具体候选动作**；所以同一组内的两个候选得到相同
  宏观分，它只能在“动作组不同”（如召出魔法牌 vs 召唤使魔 vs 结束回合；轮抽魔法牌 vs 使魔牌）
  之间改变选择——因为候选在同一个决策里可能属于不同组。
- 本季上下文值：
  `CTX(c) = timeBias[s] + cardTime[id][s] + PAIR(id)`
  - `PAIR(id) = Σ_{own j≠id} dot(pairSynergy[id], pairSynergy[j])
             + Σ_{opp j} dot(pairCounter[id].out, pairCounter[j].in)`
  - `own` = 自己手牌 ∪ 已打出 ∪ draftHand ∪ drafted（按卡 id 去重）；
    `opp` = 对手**已打出**的牌（按 id 去重）。
  - 因此 `pairSynergy` 是双向点积（对称相加），`pairCounter` 是有向的：评估我方 id 时用
    己方 `out` 对对方 `in`。
- `EV(c)` = 卡的基础价值（见 §2）。
- `DRAFT(c)` = 轮抽价值（见 §2）。
- 出牌时 `cardTypeOf(c)`：`magic_item` 归 magic 组，其余（familiar）归 familiar 组。
  标准池 50 张里 37 魔法物品 + 13 使魔。

## 2. 公共价值函数

`EV(c) =`
```
 est.points       * weights.cardPoints
+est.crystals     * weights.crystal
+est.energy       * weights.energy
+est.draw         * weights.hand
+est.activations  * actions.activationPresenceValue
+est.reserveSlots * weights.energy * actions.reserveSlotValue
+est.gauge        * actions.gaugeCardValue
+cards[id].value
+CTX(c)
```

`DRAFT(c) =`
```
EV(c)
- est.cost * actions.draftCostPenalty
+ (draftPrior ? 内置 BGA 赢家轮抽先验 draftCardScore(id)   // 不是基因，固定
             : cards[id].draft)
```

- 当前所有正式路径（chushou、A2、v3 进化评估、v4）都是 `draftPrior = true`，所以
  **`cards[].draft` 95 个基因实际上不参与决策**。只有测试
  `test/zero-interaction.test.ts` 和 `scripts/evaluate-v3.ts --opponent-legacy-draft`
  会关掉它。

## 3. 各动作打分

### summon（召唤）
```
EV(c)
- est.cost * weights.energy * actions.summonCostPenalty
+ weights.hand * actions.summonHandBonus
+ actions.summonBase
+ (gaugePressure ? -weights.gauge * actions.summonGaugePenalty : 0)
+ MAC(summon_magic | summon_familiar)
```
- `gaugePressure = (player.played.length + 1 >= player.gauge) ? 1 : 0`。
- 策略层再按 `thresholds.minSummonScore` 否决：
  `score < minSummonScore → score -= 1000`。
- `weights.risk * 0` 这一项永远为 0（`risk` 是死基因）。

### activate（激活能力）
```
base =
  abilityKey == 'crystal_to_energy' : weights.energy - actions.crystalToEnergyValue * weights.crystal
  abilityKey == 'energy_to_crystal' : weights.crystal
  其它 :
    amount   * weights.energy * actions.activationAmountValue
  + crystals * weights.crystal
  + weights.tempo * actions.activationTempoValue
  - cost     * weights.energy * actions.activationCostPenalty
score = base + cards[id].activation + CTX(c) + MAC(activate)
```
- `amount = ability.amount ?? def.effect.amount ?? 1`
- `crystals = ability.crystals ?? def.effect.crystals ?? 0`
- `cost = def.effect.cost ?? 0`
- 注意 `cards[id].activation` 只在这里使用；`cards[id].value` 通过 `EV` 不进入激活。

### transmute（能量转换）
```
value = view.transmuteValues[element] 的 value（缺省 1）
若 value >= 2: score = value * weights.crystal
否则若 month < thresholds.saveEnergyMonth
      且 handCount > 0
      且 四元素能量合计 <= thresholds.saveEnergyReserve:
    score = -0.5                      // 前期存能量，固定常数
否则: score = value * weights.crystal
score += elements[element] + MAC(transmute)
```
- `elements`（4 个）只在这里使用。

### use-badge（徽章 1–4）
```
penalty = actions.badgePenalty（2 人局恒生效）
type 1: weights.badge * 0.5 - penalty
type 2: weights.crystal * 1.5 - penalty
type 3: weights.gauge + actions.badge3Base
        + ((hand > 0 && (gauge - played.length) < hand) ? actions.badge3UsefulBonus : 0)
        - penalty
type 4: weights.crystal * 2 - penalty
score += MAC(badge)
```
- `weights.badge` 只在 type 1 的 0.5 倍里出现；`badge3Base`/`badge3UsefulBonus`/`badgePenalty`
  见下。

### draft-dice（季节骰子选择）
```
score =
  (rewards.summon  ? (hand > 0 ? 2.2 : 0.8) : 0)
+ (rewards.crystals ? rewards.crystals * weights.crystal : 0)
+ (rewards.card ? 0.8 : 0)
+ (rewards.transmute ? 1.4 : 0)
+ Σ_element rewards[element] * 1.2        // 每种奖励 1.2，固定
+ MAC(choice)
```
- 该动作只用到 `weights.crystal` 和 `macro.choice`；其余都是固定常数。

### resolve-choice（各种待选）
- `choice` 是对象且含字符串 `id` 时，按固定表：
  - `gauge` → `weights.gauge + 0.6`
  - `energy` → `weights.energy`
  - `transmute` / `transmute_all` → `weights.crystal * 1.5`
  - `draw` → `weights.hand * 1.2`
  - 其它 → `0.1`
- 若是 uid 列表（或对象里的 `uid`/`uids`）：
  `score = Σ_uids ( pendingChoice.kind === 'sacrifice_cards' ? -EV(card) : EV(card) )`，
  另外若牺牲的是**场上已打出**的牌再 `-0.5`。
- 全部再 `+ MAC(choice)`。

### draft-pick（轮抽选牌）
```
DRAFT(c) + MAC(draft_magic | draft_familiar)
```

### organize（组牌）
```
Σ_{action.cardUids 中的每张牌} ( DRAFT(c) + MAC(draft_magic | draft_familiar) )
```
- 注意每个候选的 `cardUids` 是打包好的组合，不是逐张选择；这里对组合内每张牌累加。

### end-turn（结束回合）
```
actions.endTurnBase + MAC(endTurn) + thresholds.endTurnBias
```

## 4. 策略层/平局

- `minSummonScore`：见 summon。
- `endTurnBias`：见 end-turn。
- 平局：`|score - best| <= 1e-9` 的候选里由 `ctx.rng.int(ties.length)` 等概率选一个，
  所以同一局面同一 seed 可复现。
- 所有分数是任意单位的标量；跨动作类型直接比较，因此各组的常数之间也存在隐式权衡
  （例如 `summonBase` vs `endTurnBase`）。

## 5. v4 planner 的 5 个基因

`planner`：
- `candidateLimit`（0–16，0=全部）：按 v3 分数排序后，只对前 K 个候选做 rollout。
- `marginThreshold`（0–1000）：v3 分数第一、第二差距 > 阈值时**跳过搜索**，直接用 v3。
- `playouts`（1–4）：每个候选独立 rollout 次数；每次对所有候选使用同一个派生种子
  （common random numbers），最后取平均终局分差。
- `minMonth` / `maxMonth`（0–35）：只在 `view.phase === 'play'` 且月份落在窗口内时搜索。
- rollout 内部仍用 `prior`（即 v3 genome）作为策略，走到终局后比较
  `我的终局分 - 对手终局分`；并列时用 v3 分数高者。
- `prior` 是完整的 v3 genome（2699 基因），其用法就是 §2–§4。
- 线上（view-only）路径：`reconstructStateFromView` 先按公开 view 重建一个
  “确定性猜测状态”（不可见牌按视图计数从剩余基础池抽样）；重建失败或非 play 阶段时
  自动回退 v3。**因此 v4 planner 的实际强度取决于猜测是否接近真实隐藏状态**；
  state-aware 的 77.5%/78.75% 不能当作公平棋力。

## 6. 失效 / 半失效基因（重要）

用当前正式路径（标准池、`draftPrior = true`、`HeuristicPolicyV3`）核对：

| 基因 | 数量 | 状态 |
|---|---:|---|
| `weights.risk` | 1 | 永远乘 0，死 |
| `cards[].draft` | 95 | `draftPrior=true` 时被内置 BGA 先验替换，死 |
| `cards[].value/activation`、`cardTime`、`pairSynergy`、`pairCounter` 中属于非基础卡（id 51–94、222，共 45 张）的部分 | 45 × (1+1+12+4+8) = 1170 | 标准池只有 id 1–50 的基础卡，这些卡永远不会出现，死 |
| **合计失效** | **1266 / 2699** | 约 46.9% |

仍然生效的 1433 个：`weights` 7 个、`actions` 16 个、`cards.value` 50 个、
`cards.activation` 50 个、`elements` 4 个、`thresholds` 4 个、`timeBias` 12 个、
`cardTime` 600 个、`macro` 90 个、`pairSynergy` 200 个、`pairCounter` 400 个。

- 其中 `cards.*`、`cardTime` 的 id 集是注册表全量 95 张；在线 chushou 的
  `adapter.js` 固定 `{ pool: 'standard', extensions: ['base'] }`（基础 50 张），
  所以上面的 45 张非基础卡基因没有机会被读到。
- 这解释了为什么参数看起来很多但真正在进化的维度有限；也给新结构一个直接切入点：
  把“固定先验 + 可学习残差”设计成加法而不是替换，或者改用基础池实际会出现的特征/卡。

## 7. 设计时值得注意的事实

1. **每个动作组一个宏观分**：`macro` 只能在“不同组候选”之间打破平衡；同组候选的
   macro 分完全相同。若想让宏观特征影响“同一组内选哪张牌”，需要把特征乘到候选相关项上
   （例如按牌的 type/element/费用或 `est` 展开交互）。
2. **很多常数是硬编码而非基因**：骰子奖励权重 2.2/0.8/1.4/1.2、徽章倍率 0.5/1.5/2、
   choice 的 0.6/1.2/1.5、牺牲场上牌 −0.5、transmute 存能量 −0.5 等。它们现在不能进化。
3. **卡牌静态特征固定**：`est` 里的 points/crystals/energy/draw/... 是手写解析；可学习的是
   低幅残差（`cards.value` 实际 max |0.33|，`cards.activation` max |0.28|）。
4. **轮抽先验很强且固定**：内置 BGA 赢家模型 top1=62.39%、top3=94.54%；
   `cards.draft` 目前是“替换”而非“在它之上加残差”，而且被 `draftPrior` 关掉了。
5. **对局长度/季节窗口**：`timeBias`/`cardTime` 的季节上下文会进入 summon、activate、
   draft-pick、organize、牺牲选择的值；不进入 badge/transmute/dice/end-turn 的直接分。
6. **draft / organize 阶段 `view.month` 恒为 0**（实测 1 局），所以 `timeBias` 和
   `cardTime` 在轮抽/组牌阶段只取到 season 0；`timeBias[1..11]` 与
   `cardTime[id][1..11]` 只在 play 阶段起作用。
7. **v3 的特征全部来自公开 view**；v4 搜索若想在线上有效，需要合法的隐藏信息估计
    （当前做法是抽样重建，不是真实状态）。`draftInfo`（自己的公平轮抽知识）目前只被
    NN/BC 用，v3 完全没用。
