# 四季物语引擎的提升路径

> 结论先行：当前 champion 的 **96.0%** 是对 random/greedy 的离线指标，不等于对人类强度。
> 下一步最值得做的是**把评估对手换成 champion 联赛**，其次是对手建模/反制轮抽，
> 最后才是搜索或学习。任何改动都先用同一套 1000 局验证集验收，再谈上线。

## 1. 现在有什么、缺什么

v3（2699 基因）已经覆盖：

- 每张牌的 value / draft / activation 残差；
- 12 个季节的牌×时间权重；
- 9 组动作的 macro 特征（自己/对手的魔器、神仆、水晶、召唤等级、手牌）；
- 牌×牌的低秩协同/克制（pairSynergy 4 维、pairCounter 4×2 维）。

它没有覆盖、或只做了很粗的部分：

- **对手手牌与意图**：只知道对手已打出的牌、明牌数量和资源，不推断“他在攒什么组合”；
- **轮抽的反制**：draft 打分主要看自己，缺少“这张牌给对手有多危险”的显式项；
- **未来随机性**：骰子、抽牌的期望只做了启发式折算，没有按回合推演；
- **组合/节奏**：已知的强组合（能量引擎 + 抽牌 + 转化）没有被显式编码成模板；
- **搜索**：现在是单步 argmax，不推演“我这步打完，对手会怎么回”。

## 2. 人类策略里可借鉴的部分

公开攻略把牌大致分成三类：**产能量、产分数、抽牌/过牌**；并强调轮抽不是给牌打分，
而是“这套牌能不能形成节奏”，以及“这张牌留给对手会不会更糟”。例如：

- 早期能量引擎（沙漏、花瓶、命运之手）价值取决于能不能按时打出，而不是牌面分；
- 高费牌需要先用低费牌/能量牌铺节奏，单纯按 points/cost 排序会低估“节奏”；
- 反制轮抽（denial）和组合的上下文，往往比单卡绝对排名更重要。

参考（外部资料，仅作策略线索，不是规则权威）：

- [Seasons 策略指南（俄文，基于 BGG 讨论整理）](https://teseraru.com/article/1239707/)
- [BoardGameGeek: Seasons](https://boardgamegeek.com/boardgame/108745/seasons)
- 关于不完全信息博弈的确定化/搜索，可参考 [Determinization and ISMCTS for 斗地主](https://scholar.google.ca/citations?view_op=view_citation&hl=fr&user=ERihGdQAAAAJ&citation_for_view=ERihGdQAAAAJ:u-x6o8ySG0sC)；
  这类方法在四季的 play 阶段可以试，但必须先用同一验证集证明收益。

## 3. 按性价比排序的下一步

### A. 先建立“对 champion”的基线（0.5–1 天）

现在所有进化都是对 random + greedy 打的，champion 之间没有对局数据。先跑：

```bash
# 用现有 A1/A2 评估，champion 对 champion、交换座位、1000 局
pnpm evaluate --games 1000 --seed champ --opponent champion
```

若 A1 还没有 `champion` 对手选项，先加一个 `Policy` 适配器（直接复用 `evaluateGenomeV3`）。
验收：得到 champion 内战胜率（应接近 50%）、平均分差、每步耗时。没有这个基线，
后面任何“提升”都无法判断是真提升还是对手太弱。

### B. 联赛自对弈 / PSRO（1–2 天）

把训练对手从固定 random/greedy 换成“历史 champion + 当前种群 + 少量 random”的 league：

- 每个 genome 每代抽 3–5 个对手，按对手强度加权；
- 保留 hall of fame，避免循环克制；
- 适应度用“对 league 的胜率 + 分差”，不再只对 random/greedy。

这是最可能带来真实提升的一项：当前 B 阶段回滚、D/E 不再提升，很可能是因为
评估对手太弱、种群在拟合同一个弱点。验收：对旧 champion ≥55%，对 random 不退化。**2026-12-30 新规则（m01357）**：以后候选必须**稳定赢过全部历史已接受版本（系列，当前 v3 + r2）**——逐对手 `winRate ≥ minWinRate` 且 95% Wilson 下界 `> 0.5`；联赛实现见 `docs/LEAGUE_EVOLUTION.md` 的 `--series-opponents`。

### C. 对手建模与反制轮抽（1–2 天）

只使用公开信息：

- 记录对手已抽/已打出的牌、剩余手牌数、明牌资源；
- 给每张牌加一个“对手拿到它有多危险”的项（可以用 v3 的 pairCounter 或独立权重）；
- draft 评分改为 `自己的 value - λ × 对手的 gain`，λ 可进化；
- 对已知强组合（例如能量引擎 + 抽牌）加模板识别，而不是逐张牌硬编码。

验收：对 champion 的胜率提升，且不出现“为了反制而拿垃圾牌”的负分差。

### D. play 阶段的确定化搜索（2–4 天，先做原型）

四季的 play 阶段是轮流出牌，隐藏信息主要是对手手牌和牌堆顺序。可以：

1. 从公开信息（对手手牌数、已打出牌、剩余牌池）采样若干确定化状态；
2. 对每个候选动作做深度 2–3 的 rollout（对手用当前 policy 或快速策略）；
3. 用胜率/分差选择，而不是即时启发式分数；
4. 严格限制预算（例如每步 ≤50ms，A1 的 5s watchdog 足够）。

先只在 play 阶段做，不碰 draft/organize；如果对 champion 没有 ≥3pp 提升就停。
不要把搜索当成“一定更强”：确定化在隐藏信息下会有偏差，必须用验证集说话。

### E. 人类对局复盘 / 模仿（已完成第一轮）

已把 BGA 公开对局（`alpha_seasons.tar.bz2`，5,955 局）流式导入，见 [`BGA_DATA.md`](BGA_DATA.md)：

- 人类 draft Bradley–Terry 模型 holdout top-1 57.2%，而 v3 默认 draft 只有 25.5%，两者
  Spearman 仅 -0.057——当前 draft 打分和人类差得很远；
- 卡牌→胜负 logistic 的系数与人类偏好相关 0.84；
- 把胜负先验按 scale 2 加到 champion 的 `base.cards[].draft`，A2 对 champion **2000 局
  55.47%**，对 random/greedy 仍 96.4/95.5%（2026-12-30 用当前引擎复测该 55.47% 已不可复现，实为 49.9%；新最佳 `1eef8bd6801b25fa` 对 v3 55.6%，见 `LEAGUE_EVOLUTION.md`）；
- 放大先验会掉到 44.7%，说明“人类爱选”不能直接当“更强”。

下一步不是再加权重，而是把先验变成 **上下文模型**：`P(card | pack, 已选牌, 元素, pick 位置)`，
作为 Stage 0 初始化或行为克隆正则；同时给胜负模型加玩家固定效应，减少“高手爱选”的混淆。

## 4. 不建议现在做

- 完整 95×95 pair 表（数据不够，且容易过拟合）；
- 36 个月粒度（样本更稀，12 季已够）；
- 冷启动 5k 维（必须 warm start + 分段解冻）；
- 没有基线评估就上神经网络/大规模搜索。

## 5. 统一验收口径

任何新版本上线前至少跑：

1. 对 random 1000 局 ≥ 当前 96.8%；
2. 对 greedy 1000 局 ≥ 当前 95.2%；
3. 对旧 champion 1000 局 ≥ 55%（新指标）；
4. 0 失败、0 非法、p95 决策 < 50ms；
5. A1 真协议 20 局 0 非法；
6. 记录到 `docs/WORKLOG.md`，champion 产物与 genome 一起归档。
