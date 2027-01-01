> **重要更正（2026-12-31 09:45）**：§3 的 77.5%/78.75% 是 **state-aware（全图）** 评估，策略能读到对手手牌、牌库顺序、未来骰子等隐藏信息；这不是公平四季棋力，不能与 v3 系列 49–56% 直接比较，也不能作为上线依据。公平 view-only 实测见 §6：对线上 r5 约 45.8%（48 局）、对 r6 54.2%。当前线上仍是 r5。后续新结构必须在 **view-only** 口径下评估/进化。

# Genome v4 设计：先验 + 全局 rollout 规划器

> 2026-12-31。v4 是**新结构**，不是继续加宽 v3 线性特征。v3 系列停止进化；
> 新结构 = 一个完整的 v3 `prior`（动作打分器/rollout 策略）+ `planner`（搜索预算与窗口）。

## 0. v3 系列的经验（为什么停）

1. **线性动作分 + 低秩交互有天花板**。v3 有 2699 基因：95 张牌 × value/draft/activation、
   12 季时间偏置、95×12 牌×季、macro 9×2×5、pairSynergy 95×4、pairCounter 95×2×4。
   联赛逐轮只把 vs v3 胜率从 49.9% 推到 55.9%（r5），r6 候选 53.75%、未过系列验收。
   每轮都要更大的训练局数才能把选择噪声压下去，边际收益递减。
2. **特征再强，短视线性打分仍看不见真实后果**。人类 BC / NN / PPO 在 v3 上最高 49.5%；
   NN value + 1-ply 增量搜索甚至掉到 14.25%（对弱基线）——不是 NN 的错，是“用近似价值
   替代整局”太粗糙。
3. **整局 rollout 是质变**。把候选动作交给真实引擎，用 prior 打到终局比较终局分差
   （临时脚本 24 局对 v3 冠军 22-2 = 91.7%）。规则引擎里已有的能量/水晶/牌组合/时序
   信息，远比 `estimateCard` 的特征丰富；搜索直接消费真实状态转移。
4. **先验仍重要**。rollout 策略就是 prior；先验越强，终局均值越准、候选排序越靠谱。
   v4 保留 v3 先验作为可复用资产（warm start from r5 champion），只把“搜索预算”做成
   新的可进化基因。

## 1. 结构

```ts
interface GenomeV4Params {
  schema: 4;
  game: 'seasons';
  players: 2;
  policy: 'planner-v4';
  cardPoolHash: string;
  prior: GenomeV3Params;        // 2699 基因，完整 v3
  planner: PlannerParams;       // 新：搜索预算/窗口
}

interface PlannerParams {
  candidateLimit: number;   // 0=全部；2=只 rollout prior 前 2 名
  marginThreshold: number;  // prior 前二差距大于此值就不搜
  playouts: number;         // 每个候选独立 rollout 次数
  minMonth: number;         // 从第几个月开始搜（0..35）
  maxMonth: number;         // 搜到第几个月（0..35）
}
```

与 v3 的接口差异：策略实现 `StateAwarePolicy.decideWithState(state, view, candidates, ctx)`
（v3 的 `decide` 只有 view，无法在候选间模拟）。`src/policy/planner-v4.ts`：

- 只在 `view.phase === 'play'` 且候选数 > 1、月份在 `[minMonth, maxMonth]` 内时搜索；
  draft / ended 直接走 prior。
- 用 prior 的 `scoreActionV3` 给出 base 分（含 summon 阈值与 end-turn 偏置），排序。
- 若 base 前二差 > `marginThreshold`，回退 prior 决策。
- 取前 `candidateLimit` 名（0 = 全部）；对每个候选做 `playouts` 次完整 rollout：
  `seasons.reduce(state, seat, action, {now:0, rng:createRng(roundSeed)})`，
  然后由 prior 按 `generateCandidates` + `decide` 打到终局，取终局分差。
- **common random numbers**：同一 playout 轮次里每个候选都用同一种子新建 RNG，
  减小候选间比较的随机性。平局按 base 分高的候选。
- 选平均终局分差最大的候选。

搜索是**无参数更新**的（不改 prior 权重），所以 v4 的进化只动 `planner` 五个基因；
`prior` 作为固定 warm-start。后续若要更强，可再联合进化 prior 的小子集或学习价值截断。

## 2. 规划器基因的进化

`scripts/evolve-v4.ts`：planner 基因 GA（精英保留 + 锦标赛选择 + 均匀交叉 + 逐基因变异），
适应度 = `winRate + 0.005 × avgMargin`（两个对手聚合），每个 genome 用同一批 pair seed
（配对比较），子进程调用 `scripts/evaluate-v4.ts`。运行记录在 `data/evolve-v4/`
（`generation-*.json`、`result.json`、`best.json`）。

本轮运行（2026-12-31，8-9 分钟；`data/evolve-v4/result.json`）：

| 代 | genome | planner（limit, margin, playouts, 月份窗） | 训练 16 局胜率 | avgMargin | fitness |
|---|---|---|---:|---:|---:|
| 0 | `0b9624d4db16f7ad`（起点，v3 r5 prior） | 2, 1000, 1, 0–35 | 75.00% (12-4) | 33.25 | 0.9163 |
| 0 | `74e68419bf070c21` | 6, 1000, 1, 20–35 | 68.75% (11-5) | 26.00 | 0.8175 |
| 0 | `f9a7b307c152906b` | 3, 1000, 1, 0–35 | 62.50% (10-6) | 29.75 | 0.7738 |
| 0 | `8db9cab3212e6a0e` | 1（不搜）, 1000, 1, 0–23 | 37.50% (6-10) | -1.63 | 0.3669 |
| 1 | **`b7c56992fb29ea26`（best）** | **6, 1000, 1, 12–35** | **81.25% (13-3)** | **36.06** | **0.9928** |
| 1 | `cf4654d5abbc4906` | 3, 10, 1, 0–35 | 62.50% (10-6) | 27.69 | 0.7638 |
| 1 | `bbb94df45ad07dc2` | 2, 1, 1, 0–23 | 62.50% (10-6) | 15.75 | 0.7038 |

训练集是 4 pairs × 2 座 × 2 对手 = 16 局/基因组，样本很小、选择有噪声；因此 best 必须看独立种子
benchmark（下一节）。可确认的是：关闭搜索（candidateLimit=1）只有 37.5%，搜索带来质变；
`candidateLimit=2` 的起点 75%，gen1 的“只搜 12 月以后、放宽到 6 候选”达到 81.25% 并成为 best。


## 3. Benchmark（v3 与 r6）

**独立种子**（`seedBase=630000`，与训练 seed 620000 不重叠）40 pairs、每个 pair 对每个对手换座打 2 局。**注意：本表是 state-aware/全图 oracle，不是公平对弈强度；公平 view-only 见 §6。**：

| 对手 | 局数 | 胜-负-平-失败 | 胜率 | Wilson 95% | 平均分差 |
|---|---:|---|---:|---|---:|
| v3 `e816f55f0506f071` | 80 | 62-18-0-0 | **77.50%** | 67.2%–85.3% | — |
| r6 候选 `3db0625578f0c65f` | 80 | 63-17-0-0 | **78.75%** | 68.6%–86.3% | — |
| 合计 | 160 | 125-35-0-0 | **78.125%** | 71.1%–83.8% | **+40.925** |

genomeId `b7c56992fb29ea26`（planner 6/1000/1/12–35）。两个对手的 Wilson 下界都在 0.67 以上，
远离 0.5；对 r6 候选（v3 系列里 53.75% 验证、对 r5 50.8% 的版本）达到 78.75%，
对 v3 `e816`（系列基准）达到 77.50%——相比 v3 系列 49–56% 的胜率是质变。
训练集 16 局上的 81.25% 与独立 160 局上的 78.125% 接近，未见过拟合迹象。

原始汇总在 `data/evolve-v4/bench-v3-r6-agg.json`（`data/` 不入库）；复现命令见 §5。

## 4. 成本与限制

- 单局明显变慢：本轮 benchmark 160 局用 4 个 worker 约 9 分钟（折合约 13–14 s/局 CPU，v3 约 0.27 s/局，约 50×）。
  搜索只在 play 阶段，rollout 到终局是主要开销；best 的 `candidateLimit=6` 只搜 12 月以后。
- 搜索到的“最优”是**终局分差**，不是胜率；平局/极小分差时按 base 分回退。
- draft 阶段没搜；当前实现也不做 2-ply（rollout 内部就是 prior 直接走）。
- 80 局/对手的 Wilson 95% 区间约 ±8-9pp；正式结论需要更大样本。
- 下一步：2-ply / 学习价值截断、rollout 并行化、draft 阶段的搜索、
  prior 与 planner 联合进化、以及把 v4 planner 接入 chushou（需先过全系列/系列验收口径）。

## 5. 复现

```bash
# 单个 v4 genome 对一组 v3 对手（每 pair 对每个对手换座打 2 局）
pnpm evaluate:v4 -- --genome data/evolve-v4/best.json \
  --pairs 40 --seed-base 630000 --out data/evolve-v4/bench.json \
  --opponent v3=data/evolve-v3/champion.json \
  --opponent r6=data/evolve-league-r6-candidate.json

# planner 基因 GA（从 r5 包装，对手 v3+r6）
pnpm evolve:v4 -- --start data/evolve-league-r5-champion.json \
  --opponent v3=data/evolve-v3/champion.json \
  --opponent r6=data/evolve-league-r6-candidate.json \
  --population 5 --generations 2 --pairs 4 --seed-base 620000 --workers 3 \
  --out data/evolve-v4
```

`data/evolve-v4/best.json` 是新结构产出的 genome（v4 包装）。

## 6. 线上（chushou）约束：view-only 复核（2026-12-31）

上面的 77.5% / 78.75% 是 **state-aware** 结果：评估时策略能拿到完整 `SeasonsState`
（含真实牌序/对手手牌/未来 RNG）。chushou 是普通玩家客户端，实时通道只发裁剪后的
`SeasonsGameView`，且 `newSeed = randomBytes(16)` 的 seed 不对外（`snapshot`/`update` 只带
view；replay 仅 finished 对局）。因此线上若直接接 v4，只能在 view-only 下搜索。

做了两件事：

1. `src/policy/view-state.ts`：从 `SeasonsGameView` + 计数守恒重建 `SeasonsState`
   （2 人 base 池 play 阶段；可见牌/能量/水晶/手牌/played/骰子/标记全部恢复；不可见的
   对手手牌、牌库、墓地按剩余 base 牌池用确定性 RNG 抽样；计数不守恒/有 replica/有
   pending choice 时返回 null，回退 prior）。
2. `src/chushou/engine-entry.ts`：schema 4 时构造 `PlannerPolicyV4` 并使用重建 state；
   schema 3 行为不变。

重构正确性：在 state-aware v3 对局中比较重建视图与实际视图，94 个 play 决策有 86 个完全
一致；差异仅 `draftInfo`(8)、他人 `drafted/organize*`(190)、`canUndo`(3)，没有能量/水晶/
手牌/played/骰子等关键 play 字段差异。

**view-only 棋力**（`scripts/eval-view.ts`，K=1，seed 无重叠）：

| 版本 | 对手 | 局数 | 胜-负-平 | 胜率 | avgMargin |
|---|---|---:|---|---:|---:|
| online-k2 `3041b48737bef1e2`（planner 2/1000/1/12–35） | r5 `35b0508a95ab3909` | 48 | 22-26-0 | 45.83% | -6.56 |
| 同上 | r6 `3db0625578f0c65f` | 48 | 26-22-0 | 54.17% | -1.94 |
| 同上（minMonth=30） | r5 | 48 | 22-26-0 | 45.83% | +0.125 |
| best `b7c56992fb29ea26`（planner 6/1000/1/12–35） | r5 | 15（提前停） | 5-10-0 | 33.3% | -13.47 |

（r5 就是当前 chushou 线上的 genome；online-k2 由 best 改 planner 派生，id
`3041b48737bef1e2`，存 `data/evolve-v4/online-k2.json`。）

**结论：v4 的强增益主要依赖完整 state/未来 RNG，view-only 下对线上 r5 无稳定优势
（约 46–54%，48 局），best 的 k6 更差；因此没有部署 v4，线上保持 r5。** 要上线必须先把
新结构在 **view-only** 评估下重新进化（或找到合法的完整状态通道，但当前没有）。
`view-state.ts` / `engine-entry.ts` 已保留，供后续 view-only 结构复用。

## 7. view-only 大样本复核：K（determinization 次数）是关键旋钮（2027-01-01）

§6 的 view-only 结论只基于 48 局（Wilson 95% 约 32–60%），统计不足；本轮把样本放大。
新增 `scripts/build-eval-view.ts` + `pnpm build:eval-view`（单文件 bundle，af3 无
node_modules 也能跑）。口径与 §6 相同：`eval-view.ts`，prior = r5，对手 r5
`35b0508a95ab3909` / r6 `3db0625578f0c65f`，focusSeat=0，每个 shard 用唯一 seedBase
（`v4view-<tag>-s0..7`）。

**改动前（隐藏牌从剩余 base 池均匀抽样）**：

| 配置 | 对手 | 局数 | 胜-负-平 | 胜率 | Wilson 95% | avgMargin | CPU/局 |
|---|---|---:|---|---:|---|---:|---:|
| c=2, K=1 | r5 | 400 | 178-222-0 | 44.50% | [39.7,49.4] | -4.56 | 2.4s |
| c=6, K=1 | r5 | 400 | 180-220-0 | 45.00% | [40.2,49.9] | -7.40 | 4.8s |
| c=2, K=4 | r5 | 200 | 110-90-0 | 55.00% | [48.1,61.7] | +5.11 | 8.9s |

- K=1（单次 determinization）确实略低于 50%（44.5% / 45.0%）——§6 的 45.83% 不是偶然；
  c=6 与 c=2 没有实质差别，之前 15 局 33% 是小样本。
- **K=4（每个决策 4 次 determinization 多数投票）升到 55.0%**（200 局，Wilson 下界 48.1%）。
  K 是 view-only 的关键旋钮：单个隐藏牌抽样的 rollout 值噪声太大，平均 4 次后才显出
  planner 的优势。

**改动：用轮抽情报约束隐藏牌（`view-state.ts`）**。2 人局第 2–9 抓的对手拿牌可由自己的
手牌传递精确推出，`view.draftInfo` 已经下发了这些具体牌（含 uid）。原实现忽略它们，把
对手手牌 / 两年牌库当作从整池均匀抽样，是 view-only rollout 最大的信息浪费。
现在 `reconstructStateFromView` 先取 `draftInfo.groups` 中属于对手且当前不可见的牌，
优先放进对手隐藏区（hand / library2 / library3）、再放弃牌堆，最后才从剩余池随机填；
对手的 8 张已知牌通常正好覆盖其全部隐藏区（实测 month 6、对手 1/3/3 张时 7 张全钉死）。
若与可见计数不守恒（如牌移出游戏），则退回原来的均匀抽样，不拒绝重建。
新增 `test/view-state.test.ts` 5 例（可见字段完全一致、draftInfo 已知牌进入隐藏区、
uid 唯一且每 id ≤2 份、同 seed 确定、无 draftInfo 仍可重建）。

**改动后**（af3，同 seedBase 配对）：

| 配置 | 对手 | 局数 | 胜-负-平 | 胜率 | Wilson 95% | 配对 McNemar |
|---|---|---:|---|---:|---|---|
| c=2, K=1 | r5 | 400 | 200-200-0 | 50.00% | [45.1,54.9] | 36→58（+5.5pp，p=0.030） |
| c=2, K=4 | r5 | 400 | 231-169-0 | 57.75% | [52.9,62.4] | 200 局配对 110→120（p=0.21） |
| c=2, K=4 | r6 | 400 | 228-172-0 | 57.00% | [52.1,61.8] | — |
| c=2, K=4 | v3 | 350 | 229-121-0 | 65.43% | [60.3,70.2] | 1 个 shard 崩（见下） |
| c=2, K=4 | r2 | 400 | 251-148-1 | 62.88% | [58.0,67.5] | — |
| c=2, K=4 | r3 | 1000 | 561-437-2 | 56.10% | [53.0,59.2] | 首批 400 局 54.37% + 新 seed 补测 600 局 57.33% |

- draft intel 约束对 K=1 提升 5.5pp（配对 McNemar p=0.030，显著）；对 K=4 配对 200 局同向
  +5pp（不显著）。
- **K=4 + draft intel、prior=r5，对线上 r5 = 57.75%（400 局，Wilson 下界 52.9%）**。
  对 r6 = 57.00%（400 局，Wilson 下界 52.1%）。两个对手都达到「逐对手 ≥53% 且 Wilson 下界 >0.5」，
  这是 view-only 下第一次稳定超过当前线上 r5。
- 成本：K=4 约 **8.9 s/局 CPU**（v3 约 0.27 s/局）；一局约 90 个决策，平均约 0.1 s/决策。
- `src/chushou/engine-entry.ts` 的 schema 4 分支已改为 **K=4 多数投票**
  （`PLANNER_DETERMINIZATIONS = 4`），与 `eval-view.ts` 的 ViewTunePolicy 同逻辑；新增
  `test/chushou-planner.test.ts` 2 例（month≥12 合法候选 + 确定性、pending 回退 prior）。

**「20,000 步死循环」已定位并修复（2027-01-01 23:10，非引擎问题）**：`v4view-k2k4-v3-s4:1` 这局
用 v4 K=4 跑到 20,000 步 `ERR_STEP_LIMIT`；同 seed、同对手换成纯 r5 vs v3 也 20,000 步。
根因不是引擎：座位 1（v3 策略）在 month 24 反复 `activate` 梦境药剂（card id 24），此时
gauge=4 < played=5、手牌 7 张全部 `summonError=召唤等级不足`，引擎按
`docs/reference/费用预检.txt` 返回 `dream_unavailable`（仅 `cancel`），取消后状态原样回滚、
不标记激活；无状态策略在相同 view 上重复同一动作形成空转。**修复**：`src/policy/candidates.ts`
的 `activateCandidates` 对卡 24 增加 `dreamFreeSummonPossible()`（`gauge >= played.length`
且手牌至少一张非 222/73、无 `no_free_summon`、`canSummonConditional` 通过才发 activate）；
`test/candidates.test.ts` +3 例。修复后该 seed 190 步 / 0.25s 正常结束（80-33），
`eval-view 2 "v4view-k2k4-v3-s4" 4 2 12` 2 局 0 failure（game1 104-40）。
`scripts/eval-view.ts` 仍保留 `ERR_STEP_LIMIT` 捕获按败局记（margin -200）作为兜底；
之前 v3 那 shard 因此只有 350 局。v3/r2/r3 是对手包里的 r3 `ca06179329be75c1` 等已上线系列版本。

**系列验收（按 m01357 口径逐对手）**：r5 57.75% / r6 57.00% / v3 65.43% / r2 62.88% /
r3 56.10%（1000 局），**全部 ≥53% 且 Wilson 95% 下界 >0.5**（r3 首批 400 局 54.37% 下界 49.5%
没过，追加 600 局新 seed 后合并 1000 局 56.10%、下界 53.0% 才过线）。
按 12-19 授权可以更新 chushou（见 chushou `docs/WORKLOG.md` 2027-01-01 条）。

## 8. 搜索预算配对 A/B：K / candidateLimit / playouts（2027-01-02）

§7 定下线上 K=4、c=2 后，本轮在不改 genome/prior 的前提下回答「多给搜索预算是否更强」。
af3 A10G 夜间，8 进程 × 50 局 × 8 shard = **400 局/配置**，seedBase 与 §7 相同
（`v4view-k2k4-r5-s0..7`），对手 = 线上 r5 `35b0508a95ab3909`。评估 bundle 用含 2027-01-01
梦境药剂空转修复的最新源码重打（`eval-view-draftinfo2.mjs`）；同种子基线与 §7 相差仅 1 局
（231-169 → **232-168**），说明修复对这批对局几乎无影响。

| 配置 | 局数 | 胜-负-平 | 胜率 | Wilson 95% | avgMargin | 配对 vs K4c2 | CPU/局 |
|---|---:|---|---:|---|---:|---|---:|
| **K=4 c=2 playouts=1（线上）** | 400 | 232-168-0 | **58.00%** | [53.1,62.7] | +5.78 | — | 8.38s |
| K=8 c=2 playouts=1 | 400 | 232-168-0 | 58.00% | [53.1,62.7] | +8.54 | 45/45，McNemar p=1 | 16.35s |
| K=4 c=4 playouts=1 | 400 | 215-184-1 | 53.87% | [49.0,58.7] | +2.79 | 66/49，p=0.135 | 14.53s |
| K=4 c=2 playouts=2 | 400 | 236-164-0 | 59.00% | [54.1,63.7] | +9.17 | 43/47，p=0.752 | 16.39s |

- **K=8**（每个决策 8 次 determinization 多数投票）与 **playouts=2**（同一 determinization 内
  2 次不同随机种子的整局 rollout）都只把平均分差做大（+5.78 → +8.54 / +9.17），胜率在
  400 局样本下与 K=4 统计不可区分（McNemar p=1 / 0.752），成本翻倍（约 16s/局 CPU）。
- **c=4** 把候选池从 prior 前 2 名扩到前 4 名，反而掉到 53.87%（Wilson 下界 0.49，连系列
  验收的 >0.5 都过不了；与基线差 4pp 也不显著 p=0.135）——扩候选引入的 rollout 噪声大于
  多找到好动作的收益。
- **结论：线上继续 K=4 c=2 playouts=1**，不把翻倍成本换一个测不出来的 +1pp；chushou 不改
  （genome online-k2 `3041b48737bef1e2`，`PLANNER_DETERMINIZATIONS=4`）。在 r5 prior 下，
  v4 planner 的搜索预算（determinization / 候选数 / playout 维度）已饱和：要再涨棋力得换
  更强先验/rollout 策略，或把搜索扩展到目前不搜的 `draft`/`organize`（`view-state.ts` 目前
  只支持 2 人 base 池 play 阶段），而不是继续加预算。
- 工具：`scripts/eval-view.ts` 新增**可选第 8 个参数 playouts**：
  `node eval-view.mjs <games> <seedBase> <K> <candidateLimit> <minMonth> <opponent> [playouts]`；
  不传时保持 genome 里的 playouts。`pnpm build:eval-view` 即可打进单文件 bundle。
- 本轮只改 AI 仓脚本/文档，未改 `bgx_seasons/src/**`、未部署宿主。
