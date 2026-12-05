# Genome v3 设计草案：牌 × 时间 × 牌牌交互（约 5.1k 基因）

> 目标：在 v2（317 基因）之上，把“牌与当前年+月”“牌与牌”的交互显式参数化，参数量提高一个数量级，并给出一套能真正跑完的训练 schedule。
> 本文是设计稿，不改 `schema:1/2` 的现有行为。

## 1. 结论

可以做到约 **5103 个基因**，核心不是再加一堆独立权重，而是把交互写成**结构化张量**：

| 组 | 数量 | 说明 |
|---|---:|---|
| `base` | 317 | v2 的全局权重/动作常数/卡牌主残差/元素/阈值 |
| `cardTime` | 95 × 36 = 3420 | 每张牌在每个“年+月”桶的残差 |
| `timeBias` | 36 | 全局时间偏置（前期抢节奏/后期抢分） |
| `pairSynergy` | 95 × 6 = 570 | 自己手牌/场上两张牌的协同（对称低秩） |
| `pairCounter` | 2 × 95 × 4 = 760 | 自己牌 vs 对手场牌的克制（有向低秩） |
| **合计** | **5103** | 约为 v2（317）的 16.1 倍；相对 v1 的 10 个参数则多约两个数量级 |

`view.month` 已经是 `0..35`，正好是 3 年 × 12 月，所以 `cardTime` 用 `month` 直接索引，不需要再拆 year/month。若以后月份数变化，升 schema 并加 `monthCount`。

**诚实的限制**：5103 个自由参数、20 万局训练，平均每个参数只有约 40 局信号；能训，但必须按第 6 节的 schedule 做 warm start、分组解冻、L2 和验证集早停。直接冷启动 5103 维 = 随机游走。

## 2. 牌 × 时间

### 2.1 完整表而不是低秩

每张牌有一条 36 个月的“强势期曲线”：

```text
cardTimeValue(cardId, month) = cardTime[cardId][month] + timeBias[month]
```

它加到该牌的 `energyValue` 上，因此轮抽、召唤、激活、选择牌都会受影响。

为什么用完整 95×36 而不是低秩：

- 36 个桶是离散、可解释的，你可以直接改某张牌某个月的值；
- 10k 局 warm start 后每个 cell 至少有几百次观测；
- 低秩（例如 rank 12）只有 1572 个参数，但会把“第 3 个月”和“第 9 个月”强行绑在同一个基上，反而不好解释。

防过拟合靠：

- `cardTime` 初值来自经验优势 + 收缩，不是随机；
- 训练时加 **时间平滑罚分** `Σ_t (x[t] - x[t-1])²`，禁止 36 个点逐月乱跳；
- L2 收缩到 0，验证集不升就回退。

### 2.2 时间偏置

`timeBias[36]` 是全局项：某些月份整体更适合发展，某些月份必须抢分。它和 `cardTime` 的均值有轻微共线，但分开后更容易解释“这张牌在后期强”还是“整个后期都强”。

## 3. 牌 × 牌

完整 95×95 有 4465 个无序对，直接放开一定过拟合。用两个低秩结构，既压参数又保留主要交互：

### 3.1 协同（自己牌 × 自己牌）

```text
S ∈ R^(95×6)
pairOwn(i) = Σ_{j ∈ ownCards, j ≠ i} dot(S[i], S[j])
```

`ownCards` = 自己手牌 + 自己场上（按 `printedId` 去重）。它表达“这两张牌一起在场/一起留手牌更强”，例如需要随从数量的牌、需要魔器数量的牌、献祭素材。

### 3.2 克制（自己牌 × 对手场牌）

```text
P, Q ∈ R^(95×4)
pairOpp(i) = Σ_{j ∈ oppPlayed} dot(P[i], Q[j])
```

有向：`P[i]` 是“我打出/使用 i 时，对手的 j 对我有多大影响”。它表达“对手有某张牌时，我这套牌变差/变好”，例如对手的封印、献祭、反击。

### 3.3 作用位置

对某张牌 `i` 的动作分数：

```text
pairScore(i) = pairOwn(i) + pairOpp(i)
```

- 轮抽：`ownCards` 用“已抓到的牌”，`oppPlayed` 用对手已公开场牌；
- 召唤/激活：用当前 `hand + played` 与对手 `played`；
- `resolve-choice` 选牌：用候选牌与当前上下文。

复杂度：每次打分 O(上下文牌数 × (6+4))，上下文最多十几张，可忽略。

## 4. JSON 形状

```json
{
  "schema": 3,
  "game": "seasons",
  "players": 2,
  "policy": "heuristic-v3",
  "cardPoolHash": "sha256:...",
  "base": { "...": "v2 的 317 个基因，结构不变" },
  "timeBias": [0, 0, "... 36 个"],
  "cardTime": {
    "1": [0, 0, "... 36 个"],
    "...": "共 95 张"
  },
  "pairSynergy": {
    "1": [0, 0, 0, 0, 0, 0],
    "...": "95 × 6"
  },
  "pairCounter": {
    "1": { "out": [0, 0, 0, 0], "in": [0, 0, 0, 0] },
    "...": "95 × 4 × 2"
  }
}
```

约定：

- `cardTime` 每张牌必须是 36 个数；缺牌按全 0 补，序列化时补全 95 张。
- `pairSynergy` 每张牌 6 个数；`pairCounter` 每张牌 8 个数（`out` 4 + `in` 4）。
- 卡牌 key 仍用 `printedId ?? i`，数值升序：`1..94, 222`。
- `cardPoolHash` 由 95 张牌的 id + type + cost + points 排序后 sha256；引擎扩卡池时直接拒绝加载旧 genome，避免时间/交互矩阵错位。

## 5. 打分公式（只列新增项）

在 v2 公式基础上：

```text
energyValue(card, month)
  = v2_energyValue(card)
  + cardTime[id][month]
  + timeBias[month]
  + pairScore(id)
```

```text
draftValue = energyValue - cost * draftCostPenalty + C(id).draft
summon     = energyValue - ... + C(id).value      // 已含 time/pair
activate   = v2_activation + C(id).activation     // 已含 time/pair 通过 energyValue?
```

注意：`energyValue` 已经进入 summon/draft/choice 的基数，所以 time/pair 会自动传导；不要重复加。

`activationScore` 当前是独立公式，不经过 `energyValue`。实现时抽一个共享的：

```text
contextValue(cardId, month) = cardTime[id][month] + timeBias[month] + pairScore(id)
```

- summon/draft/choice：把 `contextValue` 加进 `energyValue` 一次；
- activation：在 `activationScore` 里加 `contextValue` 一次；
- `C(id).value` / `C(id).activation` 仍各自独立，避免同一残差被加两次。

## 6. 训练 schedule

这是本文最重要的部分。**5103 维不能直接冷启动。**

### Stage 0：warm start（10k 局，约 10–20 分钟）

用 `heuristic-v1` vs `random/greedy` 跑 10,000 局（训练 seed 1..10000），记录每局最终分差、每张牌出现的月份、每对牌的共现。

计算经验优势并收缩：

```text
cardTime[i][t] = shrink(mean_margin(i,t) - mean_margin(i) - mean_margin(t) + baseline,
                        count(i,t), k=50) * 0.5
timeBias[t]    = shrink(mean_margin(t) - baseline, count(t), k=200) * 0.5
```

`shrink(x, n, k) = x * n / (n + k)`。pair 的初值可以用同样的共现统计做截断 SVD，得到 `S/P/Q`；如果不想写 SVD，pair 先置 0，留给 Stage D。

产出 `data/warmstart-v3.json`，作为 Stage A 的初始 genome。**禁止使用验证 seed。**

### Stage A：只进化 base（317 个）

| 项 | 值 |
|---|---|
| active genes | 317 |
| population | 32 |
| games/genome | 64 |
| generations | 40 |
| 对局数 | 81,920 |
| 预计 | 1.5–2h |

先把 v2 已有的全局/动作/卡牌主残差调好；time/pair 保持 warm start 值不变。

### Stage B：卡牌主残差 + timeBias（321 个）

| 项 | 值 |
|---|---|
| active | 285 + 36 = 321 |
| population | 32 |
| games | 64 |
| generations | 30 |
| 对局数 | 61,440 |
| 预计 | 1–1.5h |

`cardTime` 仍冻结。这一步确认“牌的主价值”和“月份主效应”方向正确。

### Stage C：cardTime（3420 个）

| 项 | 值 |
|---|---|
| active | 3420 |
| population | 32（有机器可上 64） |
| games | 64 |
| generations | 50 |
| 对局数 | 102,400 |
| 预计 | 2h（64 种群约 4h） |

只对 `cardTime` 做小步变异：

- 变异概率 0.02/基因（每个子代约 68 个 cell）；
- sigma 0.02；
- L2 + 时间平滑罚分；
- 每 5 代用 200 局验证，验证不升不替换 best。

### Stage D：pair（1330 个）

| 项 | 值 |
|---|---|
| active | 570 + 760 = 1330 |
| population | 32 |
| games | 64 |
| generations | 50 |
| 对局数 | 102,400 |
| 预计 | 2h |

pair 的初值如果 Stage 0 没做 SVD，就从小随机数开始；sigma 0.02，L2 强一些（防止 embedding 范数爆炸）。

### Stage E：全量精调（5103 个）

| 项 | 值 |
|---|---|
| active | 5103 |
| population | 32 |
| games | 64 |
| generations | 30 |
| 对局数 | 61,440 |
| 预计 | 1–1.5h |

sigma 0.01、变异概率 0.01，只做微调；验证集不升就回滚到 Stage D champion。

**总计**：约 200 代、409,600 局；单线程按 0.06 秒/局约 **7 小时**，加 warm start 和验证约 **8–10 小时**。4 个 worker 并行可压到 2–3 小时。

## 7. 进化器改动

### 7.1 基因表示

- `src/evo/genes3.ts`：`GeneSpec3[]`，由 base 317 + time 36 + cardTime 3420 + synergy 570 + counter 760 生成；每个 gene 有 `key/group/min/max/default/sigma/mutableInStage`。
- 扁平 `Float64Array(5103)`；JSON 只用于读写和用户调整。
- `id = sha256(canonicalFlat).slice(0,16)`；`cardPoolHash` 不参与 id，但加载时校验。

### 7.2 分组变异

| 组 | p | sigma | 边界 |
|---|---:|---:|---|
| base.weights | 0.70 | 0.25 | v1 窄边界 |
| base.actions | 0.35 | 0.15 | 0–10（惩罚 0–1） |
| base.cards.* | 0.05 | 0.15 | ±10 / ±8 / ±6 |
| base.elements | 0.30 | 0.20 | ±3 |
| base.thresholds | 0.50 | 0.20 | v1 边界 |
| cardTime | 0.02 | 0.02 | ±8 |
| timeBias | 0.20 | 0.10 | ±5 |
| pairSynergy | 0.02 | 0.02 | ±4 |
| pairCounter | 0.02 | 0.02 | ±4 |

`stage` 字段决定哪些组可动；未激活组不参与变异/交叉，但仍参与打分。

### 7.3 适应度

```text
fitness = winRate + 0.005 * avgMargin
        - λ_time  * mean(cardTime²)
        - λ_pair  * mean(pair²)
        - λ_smooth* mean((cardTime[t]-cardTime[t-1])²)
```

- λ 用验证集网格选，不要用训练集；
- 对手池固定为 `random, greedy, heuristic-v1, 最近两个 champion`；
- 同一代所有 genome 用同一批 seed（现有 `seedBase + pair` 已满足），降低比较噪声；
- 每代 champion 跑独立验证 seed，验证退化就保留上一代 best。

### 7.4 课程与 resume

- 每个 Stage 是一个 checkpoint 边界；`--stage A|B|C|D|E`，没给就从 checkpoint 的 stage 继续。
- Stage 之间只解冻新增组，不重置已学组。
- `metrics.jsonl` 每代记录：stage、active 组、train/val winRate、margin、L2、耗时。
- `champion.json` 带 `stage` 与 `cardPoolHash`。

## 8. 计算预算与降级方案

| 方案 | 基因数 | 200 代对局数 | 单线程预估 |
|---|---:|---:|---:|
| Lite（推荐先跑） | 3,255 | 409,600 | 7h |
| Full（本文） | 5,103 | 409,600 | 7–10h |
| XL（全 pair 矩阵） | 8,000+ | 409,600 | 7–10h，但更易过拟合 |

Lite 的砍法：

- `cardTime` 用 rank 12 低秩：`95×12 + 36×12 = 1572`，而不是 3420；
- 保留 pair 1330；
- 总计 `317 + 1572 + 36 + 1330 = 3255`。

如果只想跑 2–3 小时：Stage A+B 先跑，C/D 各 20 代，E 10 代；或者把 `games/genome` 降到 32，但验证噪声会明显变大。

**不建议**：把 population 降到 8、games 降到 12，然后声称 5103 维能进化出来——那只是把噪声拟合进权重。

## 9. 验收标准

1. **零交互等价**：`cardTime/ timeBias / pair` 全 0 时，v3 与 v2 在 ≥100 个固定 view 上动作一致。
2. **基因完整性**：5103 个 key；缺 cardTime/pair 自动补 0；同参数同 id；任一 cell 变化 id 变化。
3. **warm start 无泄漏**：只看训练 seed；验证/测试 seed 不参与统计。
4. **schedule 可续跑**：Stage A→E 每段 checkpoint/resume 正常，`--stage` 可从任意段继续。
5. **验证不退化**：每段 champion 的验证 winRate 不低于上一段；测试集只在最后看一次。
6. **性能**：单次决策 p95 仍 < 50ms（新增 pair/time 查找是 O(上下文×秩)，应远低于）。

## 10. 需要拍板

1. **规模**：Full 5103，还是先 Lite 3255？
2. **cardTime**：完整 95×36，还是 rank 12 低秩（省一半参数、更平滑）？
3. **pair**：只做协同（570），还是协同+克制（1330）？
4. **预算**：能接受 8–10 小时单线程，还是必须 4 worker / 2–3 小时？
5. **warm start**：接受先用 10k 局统计做初值，还是坚持纯进化从 0 开始？
6. **risk 死基因**：v3 是删掉，还是接真实风险特征？

确认后我先落地“schema 3 的基因注册表 + 零交互等价 + Stage 0 warm start”，这三步不改现有 v1/v2 行为；再接 Stage A/B，最后开 C/D。
