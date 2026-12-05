# Genome v3 设计草案（修订）：季节 + 宏观状态 + 牌牌交互（2699 基因）

> 修订依据：cardTime 从 36 个月缩到 12 个季节；pairSynergy 从 95×6 缩到 95×4；新增“自己/对手 × 5 个宏观状态”的感知参数。
> 本文是设计稿，不改现有 `schema:1/2` 行为。

## 1. 规模

| 组 | 数量 | 说明 |
|---|---:|---|
| `base` | 317 | v2 的全局权重、动作常数、95 张牌主残差、元素、阈值 |
| `cardTime` | 95 × 12 = 1140 | 每张牌在每个“季节”的残差 |
| `timeBias` | 12 | 全局季节偏置 |
| `macro` | 9 × 2 × 5 = 90 | 动作组 × 自己/对手 × 5 个宏观状态 |
| `pairSynergy` | 95 × 4 = 380 | 自己牌 × 自己牌协同（对称低秩） |
| `pairCounter` | 2 × 95 × 4 = 760 | 自己牌 × 对手场牌克制（有向低秩） |
| **合计** | **2699** | 约为 v2（317）的 8.5 倍；严格 10× 可把 pairCounter 升到 rank 6（+380 → 3079） |

季节索引：

```text
seasonGlobal = Math.floor(view.month / 3)   // 0..11
```

`view.month` 是 0..35，每 3 个月一个季节，正好 12 个；不需要再拆 year/month。

## 2. 牌 × 季节

```text
cardTimeValue(cardId, season) = cardTime[cardId][season] + timeBias[season]
```

它加到该牌的 `energyValue` 上，因此轮抽、召唤、激活、选择牌都会受影响。

为什么是完整 95×12 而不是低秩：

- 12 个桶很粗、可解释，直接改“某张牌在冬季值多少”即可；
- 10k 局 warm start 后每个 cell 有约 150 次观测，足够给初值；
- 低秩会把不同季节强行绑在一起，反而不好解释。

防过拟合：

- 初值来自经验优势 + 收缩，不随机；
- 时间平滑罚分 `Σ_s (x[s]-x[s-1])²`；
- L2 收缩到 0，验证集不升就回退。

`timeBias[12]` 是全局季节项：某些季节整体适合发展/抢分，和 `cardTime` 的均值分开更好解释。

## 3. 宏观状态感知（新增）

每个决策时，读 10 个数：

| 侧 | 特征 | 定义 | 归一化 |
|---|---|---|---|
| self | `magicItems` | 自己 `played` 中 `type === 'magic_item'` 的数量 | `min(n,5)/5` |
| self | `familiars` | 自己 `played` 中 `type === 'familiar'` 的数量 | `min(n,5)/5` |
| self | `crystals` | `player.crystals` | `min(n,50)/50` |
| self | `gauge` | `player.gauge`（召唤等级） | `min(n,15)/15` |
| self | `hand` | `player.handCount` | `min(n,9)/9` |
| opp | 同上 5 个 | 对手 `played/crystals/gauge/handCount` | 同上 |

归一化是**固定常数**，不再当基因；权重直接表示“这个特征最多值多少分”。

### 3.1 为什么要分动作组

如果只是把 `self.hand` 加到所有动作上，它对 argmax 没有影响（所有候选同加）。必须让“状态 → 动作偏好”有条件：

```text
macroScore(group) =
  Σ_{side ∈ {self, opp}} Σ_{f ∈ 5 特征}
    W[group][side][f] * m[side][f]
```

9 个动作组：

1. `draft_magic`
2. `draft_familiar`
3. `summon_magic`
4. `summon_familiar`
5. `activate`
6. `transmute`
7. `badge`
8. `endTurn`
9. `choice`

每组 10 个权重（2 侧 × 5 特征），共 90 个。例：

- `summon_magic.self.magicItems` 为正：场上魔器越多，越愿意继续打魔器；
- `summon_familiar.opp.familiars` 为负：对手神仆多，召唤神仆的边际价值下降；
- `endTurn.self.hand` 为负：手里牌多时更不愿意结束回合；
- `transmute.self.crystals` 为负：水晶已经很多时，继续晶化的边际收益下降。

这些参数就是“感知自己/对手的场面结构”，不是简单加一个全局常数。

## 4. 牌 × 牌

### 4.1 协同（自己 × 自己，95×4）

```text
S ∈ R^(95×4)
pairOwn(i) = Σ_{j ∈ ownCards, j ≠ i} dot(S[i], S[j])
```

`ownCards` = 自己手牌 + 自己场上（按 `printedId` 去重）。表达“这两张牌一起留/一起在场更强”。

### 4.2 克制（自己 × 对手，2×95×4）

```text
P, Q ∈ R^(95×4)
pairOpp(i) = Σ_{j ∈ oppPlayed} dot(P[i], Q[j])
```

有向：`P[i]` 是“我使用 i 时，对手的 j 对我有多大影响”。

### 4.3 作用位置

```text
pairScore(i) = pairOwn(i) + pairOpp(i)
```

- 轮抽：`ownCards` 用已抓到的牌，`oppPlayed` 用对手已公开场牌；
- 召唤/激活：用当前 `hand + played` 与对手 `played`；
- `resolve-choice` 选牌：用候选牌与当前上下文。

复杂度 O(上下文牌数 × 8)，可忽略。

## 5. JSON 形状

```json
{
  "schema": 3,
  "game": "seasons",
  "players": 2,
  "policy": "heuristic-v3",
  "cardPoolHash": "sha256:...",
  "base": { "...": "v2 的 317 个基因，结构不变" },
  "timeBias": [0, 0, "... 12 个"],
  "cardTime": {
    "1": [0, 0, "... 12 个"],
    "...": "共 95 张"
  },
  "macro": {
    "summon_magic": {
      "self": { "magicItems": 0, "familiars": 0, "crystals": 0, "gauge": 0, "hand": 0 },
      "opp":  { "magicItems": 0, "familiars": 0, "crystals": 0, "gauge": 0, "hand": 0 }
    },
    "...": "共 9 组"
  },
  "pairSynergy": {
    "1": [0, 0, 0, 0],
    "...": "95 × 4"
  },
  "pairCounter": {
    "1": { "out": [0, 0, 0, 0], "in": [0, 0, 0, 0] },
    "...": "95 × 4 × 2"
  }
}
```

约定：

- `cardTime` 每张牌 12 个数；缺牌补 0，序列化时补全 95 张。
- `pairSynergy` 每张牌 4 个数；`pairCounter` 每张牌 8 个数。
- 卡牌 key 用 `printedId ?? i`，数值升序：`1..94, 222`。
- `cardPoolHash` 由 95 张牌的 id/type/cost/points 排序后 sha256；扩卡池时拒绝旧 genome。

## 6. 打分公式

抽一个共享项：

```text
contextValue(cardId, season) =
    cardTime[id][season]
  + timeBias[season]
  + pairScore(id)
```

规则：

- `summon` / `draft` / `choice`：把 `contextValue` 加进 `energyValue` 一次；
- `activate`：`activationScore` 里加 `contextValue` 一次；
- `macroScore(group)`：按动作组**额外**加到对应动作分数上；
- `C(id).value` / `C(id).activation` 保持独立，不重复加。

示例：

```text
summonScore(card of type T)
  = v2_summonScore(card)
  + contextValue(card, season)
  + macroScore(T === 'magic_item' ? 'summon_magic' : 'summon_familiar')

transmuteScore(element)
  = v2_transmuteScore(element)
  + macroScore('transmute')

endTurnScore
  = v2_endTurnScore
  + macroScore('endTurn')
```

## 7. 训练 schedule

2699 维仍然不能冷启动。建议：

### Stage 0：warm start（10k 局，10–20 分钟）

用 `heuristic-v1` vs `random/greedy` 跑 10,000 局（训练 seed 1..10000），统计：

- 每张牌在每个季节出现时的平均最终分差；
- 每个季节的全局平均分差；
- 牌-牌共现的平均分差（可选，用于初始化 S/P/Q）。

按出现次数收缩：

```text
cardTime[i][s] = shrink(mean_margin(i,s) - mean_margin(i) - mean_margin(s) + baseline,
                        count(i,s), k=50) * 0.5
timeBias[s]    = shrink(mean_margin(s) - baseline, count(s), k=200) * 0.5
```

`shrink(x,n,k) = x * n / (n + k)`。macro/pair 先置 0；pair 若做 SVD 则用截断 SVD 初始化。

**禁止用验证 seed。**

**Stage 0 实测（2026-12-05）**：`pnpm warmstart --games 10000 --seed-base 1`，heuristic-v1 vs random/greedy（训练 seed 1..5000 × 两个座位），单进程 **919s**、峰值 RSS **158MB**、**729,367** 条观测；cardTime 非零 600 个、平均绝对值 1.0878，timeBias 从 -0.2153（第 2 季）到 +0.1544（第 11 季）。生成的 genome id `3804928f6468334c`，落在 `data/warmstart/genome.json`，报告 `data/warmstart/report.json`。

1000 局验证（seedBase 200000，未参与统计）：默认 genome **86.7%**（random 90.6%、greedy 82.8%、avgMargin 52.76），warm genome **88.4%**（random 91.2%、greedy 85.6%、avgMargin 56.08），**+1.7 个百分点且两类对手都不退化**。注意早先 60 局 baseline 报的 80.0% 是小样本噪声，1000 局才是可比的基线。

### Stage A–F

| 阶段 | 解冻内容 | 数量 | 种群 | 每 genome 局数 | 代数 | 对局数 | 预估 |
|---|---|---:|---:|---:|---:|---:|---:|
| A | base | 317 | 32 | 64 | 40 | 81,920 | 1.5–2h |
| B | 牌主残差 + timeBias | 297 | 32 | 64 | 30 | 61,440 | 1–1.5h |
| C | cardTime | 1140 | 32 | 64 | 40 | 81,920 | 1.5–2h |
| D | macro | 90 | 32 | 64 | 30 | 61,440 | 1–1.5h |
| E | pairSynergy + pairCounter | 1140 | 32 | 64 | 40 | 81,920 | 1.5–2h |
| F | 全量精调 | 2699 | 32 | 64 | 20 | 40,960 | 0.7–1h |

合计 **200 代、409,600 局**；单线程按 0.06 秒/局约 **7–10 小时**，4 worker 可到 2–3 小时。

为什么这个顺序：

1. 先定 base，避免时间/交互项去补偿一个错的主价值；
2. 再定牌主残差和季节主效应；
3. 然后放开 1140 个季节 cell（小步、平滑）；
4. 再放开 90 个宏观感知权重（维度低，容易看方向）；
5. 最后放开 1140 个 pair 参数；
6. 全量小步精调，验证不升就回滚。

### 变异参数

| 组 | p | sigma | 边界 |
|---|---:|---:|---|
| base.weights | 0.70 | 0.25 | v1 窄边界 |
| base.actions | 0.35 | 0.15 | 0–10（惩罚 0–1） |
| base.cards.* | 0.05 | 0.15 | ±10 / ±8 / ±6 |
| base.elements | 0.30 | 0.20 | ±3 |
| base.thresholds | 0.50 | 0.20 | v1 边界 |
| cardTime | 0.03 | 0.02 | ±8 |
| timeBias | 0.20 | 0.10 | ±5 |
| macro | 0.20 | 0.10 | ±8 |
| pairSynergy | 0.02 | 0.02 | ±4 |
| pairCounter | 0.02 | 0.02 | ±4 |

### 适应度

```text
fitness = winRate + 0.005 * avgMargin
        - λ_time   * mean(cardTime²)
        - λ_pair   * mean(pair²)
        - λ_smooth * mean((cardTime[s]-cardTime[s-1])²)
        - λ_macro  * mean(macro²)
```

- λ 用验证集选，不用训练集；
- 对手池：`random, greedy, heuristic-v1, 最近两个 champion`；
- 同代所有 genome 用同一批 seed（现有 `seedBase + pair` 已满足）；
- 每代 champion 跑独立验证，退化就保留上一代 best。

## 8. 计算预算与降级

| 方案 | 基因数 | 200 代对局数 | 单线程 |
|---|---:|---:|---:|
| 本文 | 2,699 | 409,600 | 7–10h |
| 严格 10× | 3,079 | 409,600 | 7–10h |
| 到 Stage B（base + timeBias） | 329 | ~143k | 2.5–3.5h |
| 到 Stage C（+cardTime） | 1,469 | ~225k | 4–5h |
| 到 Stage D（+macro） | 1,559 | ~287k | 5–6h |
| 到 Stage E（+pair） | 2,699 | ~369k | 6.5–9h |

严格 10× 的加法：`pairCounter` 从 95×4×2=760 升到 95×6×2=1140（+380），总数 3079。

如果只有 2–3 小时：跑到 Stage B（base + timeBias）或直接跑 Stage C 的前一半，先验证“季节主效应”是否值得；真正的 `cardTime` 交互要留到 4–5 小时预算。macro/pair 留到下一轮。

**不要** population 8 + games 12 硬跑 2699 维；那只是把噪声写进 cardTime。

## 9. 验收

1. **零交互等价**：`cardTime/timeBias/macro/pair` 全 0 时，v3 与 v2 在 ≥100 个固定 view 上动作一致。
2. **基因完整性**：2699 个 key；缺 cardTime/pair/macro 自动补 0；同参数同 id；任一 cell 变化 id 变化。
3. **warm start 无泄漏**：只看训练 seed；验证/测试 seed 不参与统计。
4. **schedule 可续跑**：A→F 每段 checkpoint/resume 正常，`--stage` 可从任意段继续。
5. **验证不退化**：每段 champion 的验证 winRate 不低于上一段；测试集只在最后看一次。
6. **性能**：单次决策 p95 < 50ms（macro O(1)，pair O(上下文×8)）。

**实现进度（2026-12-06）**：schema 3 注册表（`src/policy/schema3.ts`）已落地；`src/policy/features-v3.ts` 适配层与 `test/zero-interaction.test.ts` 已通过（默认 genome 与 v1 在 >500 个真实候选上逐项一致，4 个 seed 的对局 trace/state hash 完全一致）；**Stage 0 warm start 已完成**（10k 局、warm genome 验证 88.4% vs 默认 86.7%，见 §7）；**Stage A–E 已完成**（2026-12-05 20:10 → 2026-12-06 07:22，32×64/代，合计 40,830s）：A accepted 96.1%（baseline 88.4%）、B rejected 95.5%、C accepted 95.9%、D accepted 96.0%、E accepted 96.0%；最终 champion `e816f55f0506f071`，1000 局验证 **96.0%**（random 96.8%、greedy 95.2%、avgMargin 80.31），0 失败。已用新引擎 `d0b304c` 复验 1000 局，逐项一致。适配层仍未接 A2/A1 默认路径。

## 10. 已定与待定

已按用户要求定下：

- 时间粒度：**12 个季节**，不再用 36 个月；
- `pairSynergy`：**95×4**，不再用 95×6；
- 新增宏观感知：**9 动作组 × 2 侧 × 5 特征 = 90**。

仍可选（括号内为改动后的总量）：

1. **规模**：2699（本文）还是严格 10×——`pairCounter` rank 6 得 3079？
2. **macro 组**：9 组（draft 按魔器/神仆分开）还是合并成 7 组（draft 不分，-20 → 2679）？
3. **pairCounter**：保留 760（协同+克制，2699）、只做协同 380（总数 1939），还是降到 rank 2（380，总数 2319）？
4. **预算**：7–10 小时单线程全量，还是先跑到 Stage C（1469，4–5h）或 Stage D（1559，5–6h）？
5. **risk 死基因**：删掉，还是接真实风险特征（如对手下回合可召唤的最大费用）？

我的默认选择：**2699、9 组、保留克制、先跑 Stage C 验证季节交互再决定是否全量**。如果这些默认值你不反对，我下一步就落地“schema 3 注册表 + 零交互等价 + Stage 0 warm start”，然后按 A→B→C 开跑。
