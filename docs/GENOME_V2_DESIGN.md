# Genome v2 设计草案：317 个基因

> 目标：把 `heuristic-v1` 的 10 个全局参数扩展成可解释、可分组进化的 300+ 参数 genome。
> 本文是设计稿，不改变当前 `schema:1` 的行为；确认后再落地为 `schema:2` / `heuristic-v2`。

## 1. 结论先说

可以做到 300+ 参数，而且不需要引入神经网络：**把现有打分公式里硬编码的常数、以及“每张牌的特殊性”全部参数化**，自然就有 317 个基因。

但必须同时改进化器，否则参数越多越糟：

- 317 维、种群 8、每代 12 局 = 每代只有 96 局样本，绝大部分基因根本得不到稳定信号。
- 推荐预算：**种群 32、每个 genome 64 局、100 代**，约 20 万局，本机 A2 约 3–6 小时；先冻住卡牌基因，只进化 32 个全局/动作基因，再解冻。
- 卡牌基因必须带 L2 收缩/稀疏变异；否则 95 张牌各 3 个自由参数一定会过拟合训练 seed。

如果只想“参数多”，不想加计算量，建议停在 60–80 个“牌型/阶段/动作”基因；300+ 的收益必须用更多对局换。

## 2. 为什么是 317

当前 `src/policy/features.ts` 的打分由三部分组成：

1. 全局权重 8 个（`cardPoints/crystal/energy/gauge/hand/tempo/badge/risk`）。
2. 硬编码常数：召唤 +4.5、费用惩罚 0.45、徽章罚分 2.2、结束回合 0.1 等。
3. 每张牌只通过通用特征（points/crystals/energy/cost/…）间接估值，**卡牌特有的 combo、限制、上限全部丢失**。

v2 把第 2 类变成 16 个动作基因，把第 3 类变成 95 张牌 × 3 个残差：

| 组 | 数量 | 作用 |
|---|---:|---|
| `weights` | 8 | 沿用 v1 的全局权重 |
| `actions` | 16 | 原来写死的召唤/激活/徽章/结束回合常数 |
| `cards` | 285 | 95 张牌 × `value/draft/activation` 三个残差 |
| `elements` | 4 | 四种元素的晶化偏好 |
| `thresholds` | 4 | 召唤门槛、结束回合偏置、攒能量月份/储备 |
| **合计** | **317** | |

95 张牌来自 `CARD_BY_ID`：id `1..94` 加 `222`。`printedId ?? i` 作为稳定 key；以后扩卡池要升 `schema` 并加 `cardPoolHash`。

## 3. JSON 形状

```json
{
  "schema": 2,
  "game": "seasons",
  "players": 2,
  "policy": "heuristic-v2",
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
  "actions": {
    "activationPresenceValue": 0.8,
    "gaugeCardValue": 4.5,
    "draftCostPenalty": 5.0,
    "summonBase": 4.5,
    "summonHandBonus": 1.0,
    "summonCostPenalty": 0.45,
    "summonGaugePenalty": 0.6,
    "activationAmountValue": 0.5,
    "activationTempoValue": 0.2,
    "activationCostPenalty": 0.4,
    "reserveSlotValue": 1.0,
    "badgePenalty": 2.2,
    "badge3Base": 1.2,
    "badge3UsefulBonus": 1.6,
    "endTurnBase": 0.1,
    "crystalToEnergyValue": 3.0
  },
  "elements": {
    "water": 0,
    "air": 0,
    "fire": 0,
    "earth": 0
  },
  "thresholds": {
    "minSummonScore": 0,
    "endTurnBias": 0,
    "saveEnergyMonth": 30,
    "saveEnergyReserve": 6
  },
  "cards": {
    "1": { "value": 0, "draft": 0, "activation": 0 },
    "2": { "value": 0, "draft": 0, "activation": 0 },
    "...": "共 95 张"
  }
}
```

约定：

- `cards` 允许只写部分牌，缺省按 0 处理；**序列化时补全 95 张**，保证同参数同 id。
- 卡牌 key 用字符串数字，顺序按数值升序（`1,2,...,94,222`），不依赖 JSON 对象迭代顺序。
- `schema:1` 仍可加载；`promote`/`evolve` 遇到 v1 时自动迁移成 v2（卡牌残差全 0、动作常数取默认值）。

## 4. 打分公式如何接

记 `w = weights`、`a = actions`、`C(id) = cards[id]`。

### 4.1 基础牌值

```text
energyValue(card)
  = points * w.cardPoints
  + crystals * w.crystal
  + energy * w.energy
  + draw * w.hand
  + activations * a.activationPresenceValue
  + reserveSlots * w.energy * a.reserveSlotValue
  + gauge * a.gaugeCardValue
  + C(id).value
```

`C(id).value` 是“这张牌比通用特征算出来的值高/低多少”，单位是终局分。

### 4.2 轮抽/组牌

```text
draftValue(card)
  = energyValue(card)
  - cost * a.draftCostPenalty
  + C(id).draft
```

`C(id).draft` 可以表达“这张牌现在不想要，但不想让对手拿到”的 denail 价值，也可以表达费用之外的前期/后期偏好。

### 4.3 召唤

```text
summonScore
  = energyValue(card)
  - cost * w.energy * a.summonCostPenalty
  + w.hand * a.summonHandBonus
  + a.summonBase
  - gaugePressure * w.gauge * a.summonGaugePenalty
```

`gaugePressure` 仍是现有逻辑：`played.length + 1 >= gauge`。

### 4.4 激活

```text
activationScore
  = amount * w.energy * a.activationAmountValue
  + crystals * w.crystal
  + w.tempo * a.activationTempoValue
  - effectCost * w.energy * a.activationCostPenalty
  + C(id).activation
```

`crystal_to_energy` / `energy_to_crystal` 保留特判：

```text
crystal_to_energy = w.energy - a.crystalToEnergyValue * w.crystal
energy_to_crystal = w.crystal
```

### 4.5 晶化

```text
transmuteScore = value * w.crystal + elements[element]
```

`value` 仍来自引擎的 `transmuteValues`；`elements` 是四元素补充偏好。攒能量规则从写死的 `month<30 && hand>0 && reserve<=6` 变成：

```text
if (month < thresholds.saveEnergyMonth && hand > 0 && reserve <= thresholds.saveEnergyReserve)
  return -0.5;
```

`-0.5` 本身也可以再加一个 `actions.saveEnergyScore` 基因（若你想让 317→318）。

### 4.6 徽章/结束回合

```text
badgePenalty = a.badgePenalty
badge3 = w.gauge + a.badge3Base + useful * a.badge3UsefulBonus - badgePenalty
endTurnScore = a.endTurnBase + thresholds.endTurnBias
```

## 5. 基因边界与默认值

默认值必须让 v2 在“卡牌残差全 0”时**逐动作复现 v1 的排序**，这样迁移可验证。

| 组 | 默认 | 进化边界 | 变异概率 | 变异 sigma |
|---|---|---|---|---|
| `weights` | v1 值 | 沿用 v1 窄边界 | 0.70 | 0.25 |
| `actions` | 上表 | 0 – 10（惩罚类 0–1） | 0.35 | 0.15 |
| `cards.*.value` | 0 | -10 – +10 | 0.05 | 0.15 |
| `cards.*.draft` | 0 | -8 – +8 | 0.05 | 0.15 |
| `cards.*.activation` | 0 | -6 – +6 | 0.03 | 0.10 |
| `elements` | 0 | -3 – +3 | 0.30 | 0.20 |
| `thresholds` | 上表 | v1 边界 + 月份 18–36、储备 0–12 | 0.50 | 0.20 |

卡牌变异概率按“每个基因”算，不是每张牌；预期每个子代只动 10–15 个卡牌基因，避免整张基因表被一次打散。

## 6. 进化器要改什么

### 6.1 表示

- `src/evo/genes.ts`：`GeneSpec[]` 注册表（key/group/min/max/default/sigma），由它生成扁平 `Float64Array` 和 JSON。
- `GenomeV2 { schema:2, id, params }`；`id = sha256(canonical(flat)).slice(0,16)`，只哈希 317 个数值，不哈希信封。
- `mutateParams` 按组概率 + 组 sigma；`crossoverParams` 卡牌基因 50/50，全局/动作 45/45/10 或 BLX-α。
- 初始化：默认值 + 小扰动；卡牌基因 90% 保持 0。

### 6.2 适应度与评估

- **固定 seed 集**：所有 genome 在同一代用同一批 seed（现有 `seedBase+pair` 已满足），减少比较噪声。
- **对手池**：`random`、`greedy`、`heuristic-v1`、以及历史 champion；只打 random/greedy 会停在局部最优。
- **fitness**：`winRate + 0.005 * avgMargin - λ * ||genes - default||²`；λ 用验证集选，不要用训练集。
- **验证**：每代 champion 跑独立验证 seed；验证退化就不替换 best。

### 6.3 课程学习（强烈建议）

1. **Stage A（32 个非卡牌基因）**：种群 32、64 局、30 代。先把全局/动作/阈值调好。
2. **Stage B（解冻卡牌）**：从 Stage A champion 出发，卡牌基因 sigma 0.15、变异概率 0.05、L2 收缩；70 代。
3. **Stage C（全量精调）**：sigma 降到 0.05，30 代，验证集早停。

如果直接 317 维冷启动，前 20 代大概率在噪声里随机游走。

### 6.4 计算预算

本机 A2 实测约 **0.04–0.09 秒/局**（P2 1000 局 40.5s；P4 带启发式约 89s/1000 局）。

| 配置 | 对局数 | 预估 |
|---|---:|---:|
| 现默认 8×12×10 | 960 | 1–2 分钟 |
| 32×64×100 | 204,800 | **3–6 小时** |
| 64×128×150 | 1,228,800 | 17–34 小时 |

所以“几百参数”不是免费的；如果只想跑一夜，建议 32×64×100 + 课程学习。

## 7. 代码改动清单

| 文件 | 改动 |
|---|---|
| `src/policy/params.ts` | `schema:1/2` 联合类型、v2 zod schema、`migrateV1`、`defaultParamsV2` |
| `src/policy/features.ts` | `scoreAction` 接收 `SeasonsParams`，按第 4 节公式取基因；去掉硬编码常数 |
| `src/policy/heuristic.ts` | 无结构变化；阈值字段换成 v2 |
| `src/evo/genome.ts` | 扁平基因向量、分组变异/交叉、id 哈希、v1 迁移 |
| `src/evo/evaluate.ts` | 支持对手池 + 固定 seed 集 |
| `src/evo/evolve.ts` | 课程阶段、L2、验证早停、基因冻结 |
| `src/policy/store.ts` | 兼容 v1/v2；champion `schema:2` |
| `scripts/promote.ts` | 读 v1 champion 自动升级 |
| `scripts/parity.ts` | 不变（A1/A2 共用 `decideAction`） |
| `test/*` | 默认等价、基因数/边界/id、迁移、2 代 smoke、store 往返 |

## 8. 验收标准

1. **默认等价**：v2 全默认（卡牌残差 0）在 ≥100 个固定 view 上与 v1 选出同一动作（或分数完全相同）。
2. **基因完整性**：317 个 key，缺卡牌自动补 0；`id` 对同参数稳定、对任一基因变化敏感。
3. **迁移**：v1 champion 能 `promote` 成 v2，A1 可加载，`policy.canary` 显示 v2。
4. **进化 smoke**：317 维跑 2 代不崩、checkpoint/resume 正常；验证集不退化。
5. **预算**：32×64×100 能在 6 小时内跑完（本机），中途可 resume。

## 9. 需要你拍板的点

1. **规模**：317 够，还是想上 500+？500 需要再加 95 个 `summon` 残差或 95 个“阶段×牌”交互，但样本要求会再翻倍。
2. **卡牌粒度**：每张牌 3 个残差（推荐），还是只留 1 个 `value`（95 个，进化更快）？
3. **计算预算**：能接受 3–6 小时/轮，还是必须 30 分钟内出结果？后者建议停在 60–80 基因。
4. **兼容**：v1 的 `current.json` 和 champion 是否必须原地可读？推荐保留 v1 解析，只在新晋升时写 v2。
5. **`risk`**：v2 是接一个真实风险特征（例如“这步会让对手下回合拿到多少水晶”），还是直接删掉这个死基因？

确认后我按第 7 节落地；如果先只做“基因注册表 + 默认等价”两步，也可以在不改变现有 v1 行为的前提下先合入。
