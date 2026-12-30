# BGA 真实对局数据：理解、导入与用法

> 数据来自 BoardGameArena 的 Seasons 对局（`alpha_seasons.tar.bz2`，5,955 个 game log）。
> 目标不是把 BGA 动作直接抄进 BGX——两边实现不同，直接克隆会产出非法动作——而是提取
> **可迁移的先验**：人类在可见牌堆里怎么选牌、哪些牌真正带来胜率、节奏如何。
> 所有原始数据只在本机 `data/` 下，已 gitignore；不提交账号、日志、大文件。

## 1. 数据规模与质量

| 项 | 值 |
|---|---|
| 压缩包 | 1.2 GB |
| 未压缩 | 5.09 GiB / 8,469 文件 |
| game_log JSON | 5,955 |
| 可解析对局 | 5,954（1 个损坏：`downloaded_data/Hhxxyy/game_log/412681985.json`） |
| 完整 18 pick 对局 | 5,951 |
| 玩家 | 1,552 |
| draft picks | 107,118 |
| 平均月数 | 11.89 |
| 平均终局分 | 167.46 |
| 先手胜率 | 48.93% |
| 紧凑输出 | `data/bga/games.ndjson` 33MB + `draft.ndjson` 9.3MB（旧，第 9 pick 有误） |
| 可训练轮抽 | `data/bga/draft_samples.ndjson` 88,704 行 / `draft_samples_strict.ndjson` 68,242 行 |

不整包解压。`scripts/bga_import.py` 用 `tarfile` 流式读 bz2，解析完直接写 NDJSON；完整导入约 250 秒，峰值内存约 40MB。

> 完整解析方法（全事件表、状态重建、单局 timeline）见 [`BGA_LOG_PARSING.md`](BGA_LOG_PARSING.md)。
>
> 可训练的轮抽样本见 [`BGA_DRAFT_SAMPLES.md`](BGA_DRAFT_SAMPLES.md)：4,928 局完整 2 人轮抽、
> 88,704 条 pick（strict 68,242 条），从原始事件流重建，不复用旧 `draft.ndjson`。
>
> BGA 事件 → BGX 形状动作的翻译见 [`BGA_ACTION_ADAPTER.md`](BGA_ACTION_ADAPTER.md)：
> `draft-pick` 为 exact（含 pack 上下文），`summon`/`activate`/`draft-dice` 等为 partial，
> 无法映射的效果选择直接丢弃。

## 2. JSON 结构

```
{ "status": 1,
  "data": {
    "players": [{ "id": "...", "name": "..." }],
    "logs": [
      { "channel": "/table/t123", "packet_id": 1, "data": [ { "type": "...", "args": {...} } ] },
      { "channel": "/player/p85094746", "packet_id": 2, "data": [ ... ] }
    ]
  } }
```

- `/table/*`：公开事件。`summon`、`active`、`chooseDie`、`timeProgression`、`updateScores`、`simpleNode`（终局 `wins!`）。
- `/player/*`：私有事件。`newCardChoice` 给可见牌堆，`pickPowerCard` 是选择；`placeMyInLibrarynew`
  标志 draft 结束。
- draft 实际是 **8 次普通 pick + 第 9 次 `nextchoice`**（最后 2 张里选 1）。只数 `fromChoice && location=="choice"`
  会漏掉约 24% 的第 9 pick；导入器同时接受 `location=="nextchoice"`，18 pick 对局从 59% 提到 99.95%。

## 3. BGA type id → BGX printed id

两边卡池是同一套 95 张，但 BGA 的 type id 分块编号。按块映射后 95/95 全覆盖：

| BGA type | BGX id |
|---|---|
| 1..50 | 1..50 |
| 101..120 | 51..70 |
| 201..221 | 71..91 |
| 222 | 222（Replica） |
| 301..303 | 94, 93, 92（Speedwall / Orb / Crystal Titan） |

BGA `cards.py` 的英文名和 BGX `nameEn` 有 8 处别名（Dice→Die、Lewis Grayface→Greyface、
Sid Nightshade→Nightshare、Malicious Nightshade→Crafty Nightshade、Igramul→Iguramel、
Replicator→Replica、Speedwall the Escaped→Escapist、Orb of Ragfield→Ragfield's Orb）。
不要按名字匹配，按块映射最稳。

## 4. 两个离线模型

### 4.1 人类 draft 偏好（Bradley–Terry）

`scripts/bga_draft_model.py` 把每次 pick 当作“从可见牌堆里选一张”，学每张牌一个 latent value。
按 game id 的 CRC32 做 80/20 切分，同一局不会跨集。

| 模型 | holdout top-1 | log loss |
|---|---|---|
| 均匀随机（参考） | ~18% | — |
| BGX v3 默认 draft 打分 | **25.5%** | 2.18 |
| 人类偏好模型 | **57.2%** | 1.10 |

Spearman(v3 draft, 人类偏好) = **-0.057**，基本不相关。当前 v3 的 draft 打分（牌面分 − 费用×5）
和人类选择差得很远：人类高看 Vampiric Crown、Yjang's Vase、Hand of Fortune、Necrotic Kriss；
v3 因为费用惩罚把它们排到 60–90 名。

> 注意：这是“人类会选什么”的描述模型，不是“哪张牌更强”的因果估计。它只能做先验/对手模型。

### 4.2 卡牌→胜负（logistic）

`scripts/bga_outcome_model.py` 用双方 9 张牌的数量差预测胜负，L2 正则，按 game 切分。
holdout 约 67% 准确率（仅比先手基线好一点，卡牌解释力有限）。人类偏好和胜负系数的
相关系数约 **0.84**，说明“人类爱选”与“能赢”大方向一致，但仍混入玩家水平/操作。

## 5. 接到 BGX 上：先验注入与 A2 屏幕

`scripts/bga-prior.ts` 把模型 value 归一化后加到 champion genome 的 `base.cards[].draft`
（clamp 到 schema 的 ±8），生成候选 genome；`scripts/evaluate-v3.ts` 在 A2 里和 champion
镜像对打，奇偶交换座位。

已跑（300/500/1000 局）：

| 先验 | scale | 局数 | vs champion |
|---|---|---|---|
| 人类 draft | 1 | 1000 | **53.7%** |
| 人类 draft | 2 | 1000 | 51.2% |
| 人类 draft | 3 | 1000 | 49.3% |
| 人类 draft | 4/6/8 | 300 | 46.7 / 47.3 / 44.7% |
| 胜负模型 | 1 | 500 | 53.6% |
| 胜负模型 | 2 | 500 | **58.3%** |
| 胜负模型 | 2 | **2000** | **55.47%** |
| 胜负模型 | 4 | 500 | 53.1% |
| 胜负模型 | 6 | 500 | 46.8% |
| 人类+胜负（1:1） | 1 | 500 | **55.8%** |
| 人类+胜负（1:1） | 2 | 500 | 53.6% |
| 人类+胜负（1:1） | 3 | 500 | 51.6% |

结论（暂定）：
- 小比例先验有用；大比例会把“人类爱选但当前 v3 打不动的高费牌”塞进牌组，反而掉胜率。
- 胜负模型 scale 2 目前最好：2000 局 55.47%（1108/1997），相对 champion 约 +5.5pp；500 局的 58.3% 偏高，2000 局回落到 55.5%，仍在噪声之外。
- 人类+胜负 1:1 的 scale 1 在 500 局 55.8%，与纯胜负 scale 2 接近；先选更简单的纯胜负 scale 2 做候选。
- **2026-12-30 复测**：当前引擎下这个 5bf8 候选 vs v3 champion 是 **49.9%**（seed `bga-out2-confirm`，996W/1000L/4D）/ **49.65%**（seed `r2-champ-vs-v3`）；上表的 55.47% 是 2026-12-06 旧引擎的数字，已不可复现。当前最强是联赛 GA r2 champion `1eef8bd6801b25fa`（对 v3 55.6%，2000 局），见 `LEAGUE_EVOLUTION.md`。
- 不能只看 draft top-1：人类模型 top-1 57%，但把它放大到主导 draft 时 A2 掉到 44.7%。

## 6. 为什么不能直接克隆 BGA 动作

BGA 的卡效、骰面、阶段细节和 BGX 不完全一致；日志也没有合法动作掩码。把 `summon/activate`
标签当监督会训练出 BGX 里非法的动作。可迁移的是：

1. draft 牌序/组合偏好（本文件）；
2. 卡牌与胜负的弱先验（本文件）；
3. 节奏统计（第几月召唤/激活、何时晶化）；
4. 人类在“可见牌堆”上的选择模型，可作为自对弈对手或行为克隆正则。

## 7. 下一步（按代价排序）

1. **确认胜负先验 scale 2**：2000 局 vs champion 已确认 55.47%；再 vs random/greedy 各 1000，确认不退化。
2. **只改 draft，不改 value**：当前只加到 `base.cards[].draft`；试 `value` 只加一半，观察是否提升中期召唤。
3. **上下文模型**：在 Bradley–Terry 里加 pick 位置、pack 大小、已有牌/元素，做成 `P(card | pack, state)`；
   这比全局 value 更接近人类，也能解释“为什么第 9 pick 选它”。
4. **胜负模型加控制**：玩家固定效应/先手/对手强度，减少“高手爱选”混淆；用 cross-fitting 估系数。
5. **接入训练**：把先验作为 Stage 0 初始化（像 warm start 一样），而不是手工注入；
   在验证集上只接受不退化于 champion 的 genome。
6. **上线**：通过 `scripts/build-chushou-engine.ts` 重新打包 `genome.json`，chushou 适配器 3s 热加载，不需要重启。

## 8. 复现命令

```bash
# 导入（流式，不落原始解压）
python3 scripts/bga_import.py --out-dir data/bga

# 卡牌元数据 + v3 默认 draft 分
npx tsx --tsconfig tsconfig.runtime.json scripts/bga-card-values.ts data/bga/cards.json

# 可训练轮抽样本（从原始事件流重建，约 4 分钟）
python3 scripts/bga_draft_samples.py

# 人类 draft 偏好 / 胜负模型
python3 scripts/bga_draft_model.py
python3 scripts/bga_outcome_model.py

# 生成候选 genome 并和 champion 对打
npx tsx --tsconfig tsconfig.runtime.json scripts/bga-prior.ts \
  --model data/bga/outcome-model.json --prefix genome-outcome --scales 2
npx tsx --tsconfig tsconfig.runtime.json scripts/evaluate-v3.ts \
  --genome data/bga/genome-outcome-2.json --opponent champion \
  --games 2000 --seed bga-out2-confirm --out data/bga/eval-outcome-2-vs-champ-2000.json
```

## 9. 磁盘

- 原始压缩包 1.2GB；不整包解压（解压后 5.09GiB）。
- `data/bga` 约 48MB；`data/` 已 gitignore。
- 导入时只写 2 个 NDJSON，解析完即释放 bz2 流；峰值 RSS 约 40MB。
