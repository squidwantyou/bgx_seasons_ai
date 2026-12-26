# NN 训练接线：训练框架与评估口径（T9.21）

> 2026-12-22 04:00 · 状态：**BC 离线评估 + 棋力评估口径均已落地**（`pnpm bc:eval` / `pnpm nn:strength`），**训练框架已定案**（外部 PyTorch；
> 本机无 torch/numpy、只有 3.7G 内存，不装重型依赖）。**M0 φ_rule 16 维已完成并对拍**；**M1 特征/token 编码器（TS + Python 镜像）已完成并对拍**；**M1 模型（TS 前向 + Python 参考对拍 + PyTorch 训练侧）已完成、前向性能已优化**；**M2 数据/推理管线已落地并新增纯 TS 训练器**（shard 导出 `pnpm nn:shards`、`NnPolicy` + `bc:eval --policy nn`、`tools/nn/{dataset,train_bc}.py`、`src/training/nn-trainer.ts` + `pnpm bc:train`）；**2026-12-21 本机已跑纯 TS BC 训练**（e1–e5，best e4 val top1 **54.64%**，超过 heuristic-v3 48.17%）；训练器 `player_fc1` 反向维数 bug 已修并加入数值梯度回归。**2026-12-22 棋力评估已落地并跑出 e4 对 Genome v3 的 1000 局结果（**15.5%**，155/1000，远低于 ≥80% 门槛，未上线）**；**2026-12-23 修复后从零重训（5 epoch）全 val 54.13%、对 v3 1000 局 15.3%，无提升；相位消融见 §2.2**。**2026-12-23 04:00 状态价值头 + 一层搜索实验完成：confirm-200 同种子 base 31W/169L（15.5%）vs matchup 价值头 topK4 28W/170L/1D（14.25%），无提升、决策耗时 2.6×；不接入、不部署，见 §2.4**。**2026-12-24 00:00 教师自我对弈 BC（教师=Genome v3）完成：300 局 56,072 样本，从人类 BC 续训 3 epoch，val top1 73.76%；对 Genome v3 1000 局 275W/723L/1D/1F=27.55%（Wilson [24.87,30.40]），比人类 BC 15.5% 高约 12pp，但仍未达 ≥80% 门槛；且与 2026-12-08 主人裁定「Genome v3 不参与训练/教师/蒸馏」冲突，仅作探索性诊断，不部署、不接入、不沿此正式路线继续，见 §2.5**。**2026-12-24 23:00 af3（A10G）已装好 PyTorch 2.5.1+cu124，tools/nn/model.py 对拍 scripts/nn_model_ref.py 完全一致（float64 worst_diff=0、float32 1.92e-7），PyTorch BC 全量 12 epoch 约 985s，best e10 val top1 56.93%（本地 bc:eval 复核一致，0 errors），超 TS 训练器 e4 54.64%；修了 model.py reference 4D 广播 bug 与 NnBcDataset 随机顺序缓存 bug，见 §5 与 WORKLOG。**2026-12-24 04:00 起改走不依赖 v3 标签的 NN 自对弈赢家模仿（winner imitation）：首轮 300 局 27,823 样本、从人类 BC 续训 2 epoch，对 Genome v3 200 局 18.0%（vs 人类 BC 同种子 13.5%，配对 McNemar p=0.163）；第二轮自对弈 300 局 27,941 样本、续训 2 epoch，200 局 17.5%（p=0.243）；两轮均方向为正但不显著、远低于 ≥80% 门槛，不接入、不部署，见 §2.6**。**2026-12-25 04:00 AWR 优势加权自对弈（终局分差加权、不用 v3 标签）：500 局 92,227 样本（train 73,589 / val 18,638），从 PyTorch BC 续训 8 epoch；对 Genome v3 200 局 **53W119L28F=26.5%**（Wilson 95% [20.87,33.02]；decisions 71,666；mean 15.223ms；约 66.6min）（同种子起始 PyTorch BC 25.0%），未达 ≥80% → 不接入、不部署，见 §2.7**。外部 PyTorch 训练仍保留为参考/备用。**2026-12-26 04:00 全量人类数据重导出（313 局 / 48,953 样本）并在当前引擎锁下用 PyTorch 重训 12 epoch：best e7 val top1 57.98%（高于旧 55.07%），但对 Genome v3 200 局仅 34W166L=17.0%，低于同引擎同种子旧模型的 25.0%，不部署、不接入，见 §2.8**。**2026-12-26 23:00 首次 PPO（top-2 行为支持重加权自对弈）跑通：A 200 局 58W/138L/4F=29.0%（同种子行为基线 25.0%，不显著）；变体 B（lr 3e-4、8 epoch）51W/145L/4F=25.5%（p=0.896），无提升；均未达 ≥80%，不部署、不接入，见 §2.9**。**2026-12-27 04:00 PPO 第二轮（行为=PPO A topK4/temp1.5 生成 600 局 111,006 样本）：对 Genome v3 200 局 75W/117L/8F=37.5%（vs A 29.0%，McNemar p=0.015；vs 行为基线 25.0%，p=0.0009），仍远低于 ≥80% → 不部署、不接入；混合奖励（旧数据）变体 C 25.5% 无增益，见 §2.10**。

## 0. 现阶段产物

| 项 | 位置 | 说明 |
|---|---|---|
| BC 样本 v2 | `data/bc/human-samples.jsonl.gz` | 2026-12-26 重导出：313 局 / 48,953 样本；train 40,752（258 局）/ val 8,201（55 局）；gzip 184,310,962 字节；旧版 246 局/36,797 已被替换 |
| 样本 schema | `src/training/bc-export.ts` | `metadata{sampleVersion,generatorVersion,engineFingerprint,matchId,seat,seq,split,playerCount}`、`phase`、`view`、`draftInfo`、`candidates`、`humanAction`、`humanIndex`、`matchKind`、`forced` |
| 离线评估 | `src/training/bc-eval.ts` + `scripts/eval-bc.ts`（`pnpm bc:eval`） | 在 held-out 样本上算 top-1，按 phase / playerCount / matchKind / split 汇总；只看 `view+draftInfo+candidates` |
| φ_rule 16 维 | `src/nn/phi-rule.ts` + `test/phi-rule.test.ts` | `computePhiRule(view,seat,action)` / `phiRule(...)` 返回 `{phi, exact}`；200 随机局面对拍通过 |
| M1 token 编码器 | `src/nn/card-table.ts` + `src/nn/encoder.ts` + `scripts/nn_encoder.py` + `test/nn-encoder.test.ts` | `encodeState`/`encodeAction`/`encodeSample`；词表/95 张卡静态 20 维、动态 16 维；TS 与 Python 对拍 40 个随机 A2 局面（draft/play/choice、2p/4p）逐字段一致 |
| 卡表快照 | `data/nn/card_table.json`（`pnpm nn:card-table`，gitignored） | Python 训练侧读的词表/卡表；`cardPoolHash=53c39d65ee84a871`（2026-12-19）；hash 变化即训练缓存作废 |
| M1 模型 | `src/nn/model.ts` + `scripts/nn_model_ref.py` + `tools/nn/model.py` + `test/nn-model.test.ts` | TS 前向（权重校验/前向/权重文件解析）；Python 标准库参考前向；PyTorch 训练侧（`NnModel`、`collate`、权重导入导出；2026-12-24 在 af3 实跑 PyTorch↔参考对拍 float64 逐字段一致）；实测 **229,932** 参数 |
| M2 shard | `src/training/bc-shards.ts` + `scripts/export-nn-shards.ts`（`pnpm nn:shards`）+ `test/nn-shards.test.ts` | 2026-12-26 重建：48,953 样本/313 局 → `data/nn/shards/`（train 40,752 / val 8,201；按 match 聚合不跨分片，卡池 hash 写入 manifest；gitignored） |
| M2 训练侧 | `tools/nn/dataset.py` + `tools/nn/train_bc.py` | `dataset.py` 仅标准库（读 shard + `--validate`）；`train_bc.py` 需 torch（masked cross-entropy，按 val top-1 早停/存最优，导出 `bc-model.json` + `.pt` + report）；2026-12-24 在 af3 GPU 实跑 12 epoch，best e10 val top1 **56.93%**（`--cache-shards 0` 约 70s/epoch，见 §5）；2026-12-26 新数据重训 best e7 **57.98%**（见 §2.8） |
| M2 训练侧（纯 TS） | `src/training/nn-trainer.ts` + `scripts/train-bc.ts`（`pnpm bc:train`）+ `test/nn-trainer.test.ts` | 无 torch 的本机训练：手写前向/反向 + AdamW + 梯度裁剪，masked cross-entropy；与前向对拍 ≤1e-12、28 个参数数值梯度检查通过（新增 player_fc1 越界索引用例）；读同一 shard 契约，输出 `bc-model.json` + `bc-model-report.json`（不写 `.pt`）；2026-12-21 已训练 e1–e5（best e4），见 §2.3 |
| M2 推理接线 | `src/nn/policy.ts` + `scripts/eval-bc.ts` | `NnPolicy` + `pnpm bc:eval -- --policy nn --weights data/nn/bc-model.json`；随机权重全 val 冒烟：6039 样本 0 error、top1 19.64%、67.9s |
| M2 棋力评估 | `src/training/strength-eval.ts` + `scripts/evaluate-nn.ts`（`pnpm nn:strength`）+ `test/strength-eval.test.ts` + `test/nn-leakage.test.ts` | 1000 局、奇偶换座、Wilson 95% CI、单决策耗时 mean/p50/p95/p99/max；`--candidates v1\|v2`、`--no-draft-info`；隐藏字段哨兵 / rng 扰动 / fairDraftInfo 子集泄漏测试 |
| 模型规格 | `docs/seasons-ai-nn-architecture.md`（在 `bgx_seasons/docs/games/`） | 架构稿 base 224,852 参数、φ_rule 16 维、token 编码、FiLM、双线性打分头 |
| 状态价值头 + 一层搜索（实验） | `src/training/value-head.ts`、`src/training/outcomes.ts`、`src/policy/value-search.ts`、`scripts/train-value*.ts`、`test/value-head.test.ts`、`test/value-search.test.ts` | `ValueHead` 128→64→1 MLP 预测归一化终局分差；`ValueSearchPolicy` 对 base NN 的 topK 候选逐个 reduce 后用价值头评估后继（对手视角取负）+ 与 base 分混合；人类 BC 价值头 val corr 0.7708、matchup 分布价值头 val corr 0.5535；confirm-200 搜索 14.25% vs base 15.5%，未提升，未接入 |
| 教师自我对弈 BC（探索，与 12-08 裁定冲突） | `src/training/teacher-export.ts`、`scripts/export-teacher-shards.ts`、`test/teacher-export.test.ts` | 用 Genome v3 自我对弈 300 局导出 56,072 样本（train 44,734 / val 11,338）；从人类 BC 续训 3 epoch val top1 73.76%；对 v3 1000 局 27.55%（275W/723L/1D/1F）；未达门槛且违反「v3 不当教师」裁定，不部署、不接入、不继续 |
| NN 自对弈赢家模仿（探索，不用 v3 标签） | `src/training/selfplay-export.ts`、`scripts/export-selfplay-shards.ts`、`test/selfplay-export.test.ts`、`scripts/evaluate-nn.ts --out-games` | NN 自己当教师：iter1 300 局 27,823 样本（仅胜方决策），续训 2 epoch，对 v3 200 局 36W/164L=18.0%（vs 人类 BC 同种子 13.5%，配对 p=0.163）；iter2 300 局 27,941 样本，200 局 35W/165L=17.5%（p=0.243）；不显著、不部署 |
| AWR 优势加权自对弈（探索，不用 v3 标签） | `src/training/bc-shards.ts`（`labelReward?`）、`scripts/export-selfplay-shards.ts`（`--all/--top-k/--temperature`）、`tools/nn/{dataset,train_bc}.py`（`--advantage-scale/--reward-baseline`、`bc-model-final.json`） | 自对弈采样（topK2）500 局 92,227 样本；行动者终局分差做 AWR 指数加权 CE（τ=20）；续训 8 epoch；对 v3 200 局 **53W119L28F=26.5%**（Wilson 95% [20.87,33.02]；decisions 71,666；mean 15.223ms；约 66.6min）（同种子 PyTorch BC 25.0%）；不部署 |
| PPO 自对弈（探索，不用 v3 标签） | `tools/nn/train_ppo.py`、`scripts/evaluate-nn.ts` | 在 AWR 自对弈 shard（92,227 样本）上从 PyTorch BC 做 PPO-clip（行为 top-2 支持集重加权）；A 200 局 **58W/138L/4F=29.0%**（同种子行为基线 25.0%，McNemar p=0.298，不显著）；B（lr 3e-4、8 epoch）**51W/145L/4F=25.5%**（p=0.896）；未达门槛、不部署、不接入 |
| PPO 第二轮自对弈（探索，不用 v3 标签） | `scripts/export-selfplay-shards.ts`（行为=PPO A topK4/temp1.5）、`tools/nn/train_ppo.py` | 2026-12-27：新生成 600 局/111,006 样本（train 88,877 / val 22,129），从 PPO A 续训 6 epoch（val top1 best e6 62.28%）；对 Genome v3 200 局 **75W/117L/0D/8F=37.5%**（Wilson [31.09,44.39]），vs PPO A 29.0% McNemar p=0.0153、vs 行为基线 25.0% p=0.0009；混合奖励（旧 AWR 数据）变体 C **51W/144L/0D/5F=25.5%** 无增益（p=0.788）；均远低于 ≥80% → 不部署、不接入 |
| 设计稿 | `docs/seasons-ai-nn-design.md`（在 `bgx_seasons/docs/games/`） | v0.2 裁定稿 |

## 1. 训练框架（定案）

- **框架：PyTorch 2.x（CPU 或 GPU 均可）**，在外部机器/独立环境跑；本机只做数据导出、编码契约、TS 前向与离线评估。
- **不在本机装**：本机 3.7G 内存，`python3` 无 `torch`/`numpy`；训练环境要求 `torch>=2.1`、`numpy`（可选 GPU）。
- **纯 TS 训练器（2026-12-21 夜新增）**：`src/training/nn-trainer.ts` + `scripts/train-bc.ts`（`pnpm bc:train`）复刻 TS 前向并手写反向/AdamW/梯度裁剪，直接在本机训练同一 shard 契约；`tools/nn/train_bc.py` 保留为外部 PyTorch 参考实现。`--init` 可加载已有 `bc-model.json` 继续训练（Adam 动量重置）。
- 训练目录计划（M1 建）：`tools/nn/`（`dataset.py` / `model.py` / `train_bc.py` / `eval.py`），与 TS 仓同仓库、同卡表 hash；模型结构按架构稿 §3–§6。**实际参数量 229,932**（`nnModelParameterCount()` 与 PyTorch `parameter_count()` 一致）：架构稿 224,852 与实现的差异来自 effectKeys 词表 95 行（94+1 unknown）、卡 id 嵌入 96 行、token_type/region 各 8 行×64 维、FiLM 2×2,048 参数、static/dynamic 线性层偏置，以及架构稿个别行算术误差；以代码与权重文件为准。编码器镜像按本仓库既有约定放在 `scripts/nn_encoder.py`（CLI 读 `--card-table` / `--input`），卡表快照用 `pnpm nn:card-table` 导出到 `data/nn/card_table.json`。
- **数据契约**：BC 样本原样作为训练输入；编码器是唯一共享契约——TS 推理侧与 Python 训练侧必须实现同一套特征/ token 编码（架构稿 §4/§5）。训练脚本不读引擎内部状态，只读样本的 `view + draftInfo + candidates + φ_rule`。
- **shard 契约**（M2，已落地）：`scripts/export-nn-shards.ts` 读 BC v2 样本，按 match 聚合、整局不跨 shard，写 `data/nn/shards/{train,val}-{五位数}.jsonl.gz` + `manifest.json`（`version:1`、`encoderVersion:1`、`cardPoolHash`、`totals`、`splits.{train,val}.{samples,matches,shards[]}`）。每条 record 为 `src/training/bc-shards.ts` 的 `BcShardRecord{version,encoderVersion,cardPoolHash,phase,matchId,seat,seq,split,playerCount,matchKind,humanIndex,state,actions,labelReward?}`（`labelReward?` 仅自对弈 AWR 样本带：行动者座位视角的终局分差自己−其余均值），`state`/`actions` 是 `src/nn/encoder.ts` 的 `NnEncodedState`/`NnEncodedAction`（含 `phi`）；val 不参与训练/早停选型。
- **损失**：masked cross-entropy（在候选上做 softmax），支付/ability 变体可做软标签；辅助头按架构稿 §5.4 加 `0.5 L_value + 0.2 L_delta + 0.1 L_score`（需要 `(view, action, next_view)`，自对弈生成）。
- **权重契约**：float32 + metadata（`cardPoolHash`、scores 归一化常量、版本号）；PyTorch ↔ TS 前向 parity：100 个随机输入误差 `< 1e-5`（已由 TS ↔ Python 参考前向 100 例验证）。TS 前向目标单决策 `< 2ms`（含候选生成）；**2026-12-20 23:00 性能优化**（`src/nn/model.ts`：8 行转置分块线性层 + QKV 合并 + attention 列优先加权和 + Float64Array 缓冲复用，数值不变、parity 5/5 通过）：`pnpm nn:bench` 实测 **draft（14 token）forward p50 ≈1.75–1.85ms、完整 decision p50 ≈1.84–1.99ms**；**play（19 token）forward p50 ≈2.42ms、decision p50 ≈2.53ms**；**organize 完整 decision ≈48–52ms，瓶颈在既有 `generateCandidatesV2`（200 候选）而非前向**。`<2ms` 目标在 16 token 以上仍未达，受 JS 标量浮点吞吐（实测 0.9–1.0 GMAC/s）限制，列为 M1 后续性能子项；不改数值。
- **上线规则（2026-12-19 主人授权）**：一旦 NN 策略经评估确实强于当前 chushou 线上策略，直接把新引擎打包进 chushou 并重启上线，不用再等批准；更新前备份旧 `engine.mjs`/`genome.json`，更新后验证并记录回滚方式。
- **实现顺序**：M0（候选 v2 + 覆盖率 + φ_rule 对拍）→ M1（特征编码器 + PyTorch 模型 + TS 前向 + parity）→ M2（BC 训练 + held-out 评估）→ M3（2p PPO）。

## 2. 评估口径（已落地）

### 2.1 BC top-1（离线、held-out match）

- **口径**：每条样本用策略在样本自带的 `candidates` 上决策，比较 `decision.candidateIndex === sample.humanIndex`；策略抛错或返回越界下标计 `errors` 且算 miss，不中断整轮。
- **划分**：只用 `metadata.split === 'val'`（`pnpm bc:eval` 默认 `--split val`）；val 6,039 条 / 129 局（2p）。train 不用于选型。
- **顺序**：`bc:eval` 按 JSONL 原顺序流式读；单线程、`NODE_OPTIONS=--max-old-space-size=512` 可跑（6039 条约 30s）。
- **tie-break 种子**：`bc-eval:<matchId>:<seq>`（`--seed` 可改前缀）→ 结果可复现。
- **分组**：`byPhase`（draft / organize / play）、`byPlayerCount`、`byMatchKind`（exact / payment_only / forced）、`bySplit`；每桶给 samples / matched / errors / top1。
- **注意**：`organize` 候选是 149–201 个 3×3 分配组合且人类选择不唯一（同名牌、同分分配），top-1 天然很低，**不能**当强度指标；主指标看 draft / play。`forced` 只有 56 条，仅作参考。

### 2.2 棋力评估（M2/M3 用）

- 1000 局、奇偶换座、Wilson 95% CI：vs Genome v3 ≥80%（目标 85%）、vs heuristic-v1 ≥85%、vs random ≥95%（架构稿 §8.2）。
- 单决策延迟 p50/p95；泄漏测试（隐藏字段哨兵、rng 扰动、fairDraftInfo 子集/首抽不可见）。
- **实现（2026-12-22）**：`src/training/strength-eval.ts`（`evaluateStrength`，A2 自对弈；每对局奇偶换座；输出 wins/losses/draws/failures、winRate、Wilson 95% CI、decisions、decisionMs{mean,p50,p95,p99,max}、durationMs；对手支持 `random`/`greedy`/`heuristic-v1`/`champion`；`--candidates v1|v2`、`--no-draft-info`、`--max-steps`；`draftInfo:true` 时每个候选策略注入 `DraftKnowledgeBook` 的 visible knowledge）+ `scripts/evaluate-nn.ts`（`pnpm nn:strength -- --games 1000 --opponent champion --seed nn-strength --out data/nn/eval-strength-champion.json`）+ `test/strength-eval.test.ts`（Wilson 区间、换座/统计守恒/耗时、draftInfo 注入、参数校验）+ `test/nn-leakage.test.ts`（隐藏字段哨兵、ctx.rng 扰动、fairDraftInfo 子集/首抽不可见、fairDraftInfo 键集）。
- **结果（2026-12-22 04:23，e4 BC 模型，1000 局，seed `nn-strength`，v2 候选 + draftInfo=true）**：vs Genome v3（`heuristic-v3`，`data/evolve-v3/champion.json`）**155 胜 / 845 负 / 0 平 / 0 失败 = 15.5%**（Wilson 95% [13.39%, 17.87%]），远低于 ≥80% 门槛；94,205 个决策，单决策 mean 5.228ms / p50 4.344ms / p95 10.625ms / p99 19.705ms / max 39.635ms，总耗时 790,219ms。**结论**：BC 人类动作 top-1 54.64% 只是模仿指标，不等于棋力；当前 e4 不能上线（2026-12-19 上线规则要求确实强于线上策略）。报告固定落在 `data/nn/eval-strength-champion.json`（gitignored）。
- **结果（2026-12-23 00:20，修复 `player_fc1` 后从零重训的 e5/retrain 模型，seed 1，5 epoch，每 epoch 在 3200 子集 val 上选优，batch 64/lr 3e-4/decay 1e-2）**：子集 val top1 e1–e5 = 47.88 / 48.84 / 50.78 / **53.16** / 52.91%，best e4；全 val `bc:eval` **54.13%**（3269/6039；draft 46.64%、organize 15.98%、play 56.53%、exact 54.99%、payment_only 48.66%、forced 0%）。对 Genome v3 1000 局 **152W/846L/2D = 15.3%**（Wilson [13.2%, 17.66%]；96,381 决策，mean 5.231ms/p50 4.313/p95 10.568/p99 19.806/max 49.124ms，808.5s），对比 e4 的 15.5%（155W/845L）**无提升**。模型 `data/nn/bc-model-retrain-e5.json`（当前 canonical `data/nn/bc-model.json` 亦为该次重训），报告 `data/nn/bc-model-report-retrain-e5.json`、`data/nn/bc-eval-retrain-e5.json`、`data/nn/eval-strength-champion-retrain-e5.json`（均 gitignored）。**结论：`player_fc1` 反向 bug 不是棋力主因；BC 模仿 top1 不代表棋力。**
- **相位消融（200 局，seed `ablate-hybrid`，v2 候选 + draftInfo，对手 Genome v3）**：NN 只负责 draft = 32.5%（65W/135L）、只负责 play = 30.0%（60W/140L）、只负责 organize = 52.5%（105W/95L）；NN 对 heuristic-v1 = 31.5%（63W/137L）。draft 与 play 两个关键相位都显著拖累，不是单相位问题；当前 BC 策略连 heuristic-v1 都打不过。临时脚本已删除。
- **评估前修的合法性问题（都在 `src/policy/candidates-v2.ts`，已加回归测试）**：① `card_list` 非 mandatory 时一律追加空 `resolve([])`，但引擎只允许 `pending.key === 'die_draw'` 的空选择（`src/server/engine.ts:2598`；`parseCardList` 见 `src/server/rules/choice.ts:48`）→ 改为 `!mandatory && pending.key === 'die_draw'`；② `element_alloc` 在 `maxPerElement` 存在时缺省元素引擎按 0 上限（`raw > (maxPerElement[element] ?? 0)`→`choice_over_limit`），候选却用 `amount` → 改为缺省元素 cap=0。修后 100 局 smoke 0 失败、1000 局 0 失败。
- **测试用例旧快照**：`test/candidates.test.ts` 的 v1 golden snapshot 因 `summon` 动作新增 `cardUid: 26` 字段而更新（`pnpm test -- test/candidates.test.ts -u`）。

### 2.3 基线（2026-12-18，val 6,039 条，2p）

命令：`NODE_OPTIONS=--max-old-space-size=512 pnpm bc:eval -- --split val --policy <name> [--genome data/evolve-v3/champion.json]`

| 策略 | 整体 top-1 | draft (774) | organize (169) | play (5,096) |
|---|---:|---:|---:|---:|
| random-legal-v1 | 19.84% | 34.11% | 1.18% | 18.29% |
| heuristic-v1 | 39.49% | 37.34% | 8.88% | 40.84% |
| heuristic-v3（champion） | **48.17%** | **49.35%** | 5.92% | **49.39%** |
| NN BC（TS trainer，e4，清洗后） | **54.64%** | 46.77% | 18.34% | **57.04%** |

按 matchKind（heuristic-v1 / v3）：exact 39.66% / 49.10%，payment_only 42.43% / 39.47%，forced 5.36% / 7.14%。
（champion genome：`data/evolve-v3/champion.json`，`draftPrior` 默认 true。）

**NN 目标**：M2 的 BC 模型 val top-1 应显著高于 heuristic-v3 的 48.17%（draft/play 分别对比），同时棋力门槛按 §2.2。

**2026-12-21 23:00 结果**：纯 TS 训练器在本机跑完 5 个 epoch（30,758 train / 6,039 val，batch 64，lr 3e-4，weight decay 1e-2，seed 1），best epoch 4：val top1 **54.64%**（3300/6039，errors 0），draft 46.77%（362/774）、organize 18.34%（31/169）、play 57.04%（2907/5096）。比 heuristic-v3 整体 +6.47pp（draft −2.58pp、organize +12.43pp、play +7.65pp）；matchKind：exact 55.60%、payment_only 46.88%、forced 5.36%。训练记录：`data/nn/bc-model-report.json`（由 `/tmp/bc-train.log` 恢复，e1 47.66%、e2 48.92%、e3 51.88%、e4 54.64%、e5 53.90%）。**这只是人类动作拟合指标，不是棋力**；按 §2.2 还要做对 Genome v3 的 1000 局评估，暂不更新 chushou。

### 2.4 状态价值头 + 一层搜索（2026-12-23，未提升）

- **动机**：BC top-1 54% 但棋力仅 15.5%，且相位消融显示 draft/play 两个关键相位都被拖累。尝试用「价值头 + 一层搜索」补策略：让 NN 给 topK 候选打分，再模拟一步，用状态价值评估后继。
- **实现**：`src/training/value-head.ts`（`ValueHead`，输入 128 维 `NnEncodedState` 的 global/player/card 池化，128→64→1，目标为「本座位终局分 − 对手平均分」）/`src/training/outcomes.ts`（从 DB 终局分差标注样本）；`src/policy/value-search.ts` 的 `ValueSearchPolicy`：取 base NN 的 topK 候选，逐候选 `reduce` 一层，编码后继并调用价值头，若下一行动者是对方则取负；最终分 = base 分 + `policyWeight` × 归一化价值增量的缩放，另支持 `valueWeight` 与状态相关 wrapper。`scripts/evaluate-nn.ts` 增 `--value-head`、`--top-k`、`--policy-weight`、`--value-weight`；`scripts/train-value.ts` 训练人类 BC 价值头，`scripts/train-value-matchup.ts` 从 NN-vs-champion 自对弈生成分布内样本。
- **人类 BC 价值头**：26,230 train / 5,342 val（113/23 局），val RMSE **0.5927**、corr **0.7708**；topK=4 `compare-50` **0/50**（base 5/50）、topK=2 **6/50**、topK=4 冒烟 1/10。
- **matchup 分布价值头**（150 局 NN vs Genome v3，v2 候选）：22,385 train / 5,423 val，val RMSE **0.7003**、corr **0.5535**；`compare-50` topK=4 **10/50=20%**（小样本，后续未复现）。
- **confirm-200 同种子复测**（2p vs Genome v3，v2 候选 + draftInfo=true，seed `confirm-200`）：base **31W/169L/0D=15.5%**，决策 mean 5.25ms；matchup 价值头 + topK=4 **28W/170L/1D=14.25%**，决策 mean 13.851ms（约 2.6×）。搜索无提升，且 50 局的 20% 判为小样本噪声。
- **结论**：一层状态价值搜索在两个训练分布下都不胜任；value corr 0.55 的误差会直接放大成错误改选，且候选集中的 base 最优往往已不差。**不接入 chushou、不部署**；代码保留为实验分支，后续方向：胜率/soft 结果目标、置信门控（仅高价值差时改选）、2-ply/rollout、自对弈/PPO。
- 验证：`pnpm test` **32 文件 / 159 tests 全过**；typecheck 仅既有 4 文件错误、新文件 0 错；产物在 `data/nn/`（gitignored）。

### 2.5 教师自我对弈 BC（2026-12-24，探索；与 12-08 裁定冲突）

- **动机**：人类 BC（36,797 样本）对 Genome v3 仅 15.5%；价值头+一层搜索 14.25% 无提升。本轮试「蒸馏当前最强手写 AI（Genome v3 / HeuristicPolicyV3）自己的决策」，验证提升空间。
- **实现**：`src/training/teacher-export.ts`（`buildTeacherSample(trace, draftInfo, meta)` 把 A2 `onDecision` trace 转成 BC v2 样本；`decision.candidateIndex` 与候选结构不一致抛错，非决策动作返回 null；`teacherSplit(index, valEvery)`；`countByPhase`）、`scripts/export-teacher-shards.ts`（`pnpm teacher:shards`，`--games/--seed/--out/--shard-size/--val-every/--max-steps/--champion`；双方 HeuristicPolicyV3，v2 候选，每局一个 `DraftKnowledgeBook`，奇偶换座，整局不跨 shard）、`test/teacher-export.test.ts` 4 例。
- **数据**：`--games 300 --seed teacher-1` → 299 成功 / 1 失败，56,072 样本；train 44,734/239 局/24 shards，val 11,338/60 局/6 shards；相位 train draft 4,302 / organize 618 / play 39,814，val 1,080/150/10,108。
- **训练**：`--init data/nn/bc-model.json --epochs 3 --batch-size 64 --lr 1.5e-4 --weight-decay 1e-2 --seed 1`，val top1 e1 **72.56%** / e2 **72.89%** / e3 **73.76%**（draft 95.0% / play 72.3% / organize 20.0%；人类 BC 原 54.64%）。
- **棋力**：`pnpm nn:strength -- --games 1000 --opponent champion --seed teacher-eval --weights data/nn/teacher-model/bc-model.json`（v2 候选 + draftInfo）：**275 胜 / 723 负 / 1 平 / 1 失败 = 27.55%**（Wilson 95% [24.87, 30.40]），97,468 决策，mean 4.882ms / p50 4.064 / p95 9.525 / p99 19.771 / max 70.718；比人类 BC 的 15.5% 提升约 12pp，但仍远低于 ≥80% 门槛。
- **结论**：① 教师蒸馏这条方向在 300 局规模已能显著抬棋力（27.55% vs 15.5%），但离门槛还差很远；② 关键问题：**2026-12-08 主人裁定 `Genome v3 太弱，不参与训练、不当教师`（只作验收基线）**，本实验用 v3 当教师与之冲突，**仅作探索性诊断**；是否放宽由主人重新裁定，在此之前不部署、不接入 chushou、不沿此路线继续正式推进。
- 验证：AI 仓 **33 文件 / 163 tests 全过**；typecheck 仅既有 4 文件错误、新文件 0 错；`@bgx/seasons` 1536 tests 全过。模型/数据/评估 JSON 在 `data/nn/`（gitignored）。
- 其他：训练数据生成 299/300 成功，1 局失败原因未追查（stderr 未捕获）；若未来扩大生成需补可定位的失败日志。


### 2.6 NN 自对弈赢家模仿（2026-12-24，探索；不依赖 Genome v3 标签）

- **动机**：按 §2.5 的裁定，不再用 v3 作教师；改试完全自洽的路线——NN 自己与自己下，只以每局胜方的决策作 BC 标签（平局/失败/负方丢弃），v3 仅作验收基线。
- **实现**：
  - `src/training/teacher-export.ts` 抽出 `buildPolicySample(trace, draftInfo, meta, label='policy')`，`buildTeacherSample` 保留原签名并委托给它；`src/training/selfplay-export.ts` 新增 `buildSelfPlaySample(trace, draftInfo, meta)`（复用 `buildPolicySample`，matchKind exact，跳过 resign/undo/console）、`selectWinnerSamples(samples, winner)`、`selfPlaySplit(index, valEvery)`；`test/selfplay-export.test.ts` 3 例。
  - `scripts/export-selfplay-shards.ts` + `pnpm selfplay:shards`：`--games/--seed/--out/--shard-size/--val-every/--max-steps/--weights/--all`；双方 NN（`createNnPolicyFromFile`），每局独立 `DraftKnowledgeBook`，`generateActionsV2` 候选，奇偶换座，`onDecision` 收集样本、局后按 winner 过滤；manifest `input=selfplay:<nn.id>:<seed>:winner`。
  - `scripts/evaluate-nn.ts` 增 `--out-games <jsonl>`（逐局 `{index,outcome,detail}`），用于同种子逐局配对；未改变原评估口径。**注意** `bc:eval` 只读 `--input`（默认人类样本 `data/bc/human-samples.jsonl.gz`），没有 `--shards`；本轮曾误传 `--shards` 得到的“自对弈 val”实际仍是人类 val（`data/nn/selfplay-bc-eval.json`，top1 39.49%），不能当作自对弈指标。
- **iter1 数据/训练**：300 局 seed `selfplay-1`、起始权重 `data/nn/bc-model.json`（人类 BC），0 失败 / 1 平 / 299 有效，27,823 样本，winnerSeats {0:166,1:133}，平均 181.9 steps/局，1.30s/局；`--val-every 5`。续训 `--init data/nn/bc-model.json --epochs 2 --batch-size 64 --lr 1.5e-4 --weight-decay 1e-2 --seed 1 --max-val-batches 50`：train 22,344/epoch，3200 子集 val；e1 val top1 92.59%，e2 **93.28%**（draft 315→295，organize 70→64，play 2815→2626）。模型 `data/nn/selfplay-model/bc-model.json`。自对弈 val top1 是同分布胜方动作拟合，**不是棋力**；全人类 val（`bc:eval --policy nn --weights data/nn/selfplay-model/bc-model.json`）top1 39.49%（2385/6039，0 error），说明该续训牺牲人类动作拟合（54.64%→39.49%）。
- **iter1 棋力**：`pnpm nn:strength -- --games 200 --opponent champion --seed selfplay-eval-1 --weights data/nn/selfplay-model/bc-model.json --out data/nn/selfplay-strength-200.json --out-games data/nn/selfplay-games-200.jsonl` → **36 胜 / 164 负 = 18.0%**（Wilson 95% [13.29, 23.91]），18,786 决策（mean 5.243ms / p50 4.325 / p95 10.78ms），161.8s。同种子同 200 局人类 BC 基线 **27W/173L=13.5%**（Wilson [9.45, 18.93]）。逐局配对：self 独胜 21、base 独胜 12、双方皆胜 15、皆负 152；exact McNemar two-sided **p=0.163**，不显著。复跑同样 200 局得到相同 36/164 且逐局 JSONL 相同；首次手工记录 35/165（差 1 局，原因未定位），以可复现的 36/164 为准。
- **iter2（第二轮）**：300 局 seed `selfplay-2`、起始权重 `data/nn/selfplay-model/bc-model.json`，0 失败 / 0 平 / 300 有效，27,941 样本，winnerSeats {0:168,1:132}，平均 181.75 steps/局，390.2s；`--val-every 5`。续训 `--init data/nn/selfplay-model/bc-model.json --epochs 2 ...`：train 22,388/epoch，e1 val top1 96.31%、e2 **96.41%**；模型 `data/nn/selfplay-model-2/bc-model.json`。棋力同 seed/200 局：**35W/165L=17.5%**（Wilson [12.86, 23.36]），vs 基线配对 22 vs 14，p=0.243，无进一步增益。
- **结论**：① 不依赖 v3 的赢家模仿在 300 局/2 epoch 规模把对 v3 棋力从同种子基线 13.5% 提到 18.0%，方向为正；但 200 局下不显著，第二轮也没有累积提升（17.5%）；② 远低于 ≥80% 上线门槛，**不更新 chushou、不部署**；③ 当前赢家模仿只给了“哪些动作在赢家对局里出现”这一弱信号，下一步需更强目标（胜率/终局分差、价值头再验证、2-ply/rollout、规模化数据）或更多轮自对弈与人类数据混训；④ 所有样本/模型/报告都在 `data/nn/`（gitignored）。

### 2.7 AWR 优势加权自对弈（2026-12-25，探索；不依赖 Genome v3 标签）

- **动机**：§2.6 的赢家模仿只保留胜方动作、丢掉终局分差与负方信息。本轮改试 AWR（advantage-weighted regression）：自对弈对局照旧由 NN 自己下（不出现 v3 标签），但每个决策附带「行动者座位视角的终局分差」`labelReward`（自己终局分 − 其余座位平均分），loss 按 `exp(clamp((reward − baseline)/τ, −8, 8))` 加权交叉熵（τ=`--advantage-scale`）；分差大的局面权重大，负方决策与平局不再被丢弃。
- **实现**：
  - `src/training/bc-shards.ts`：`BcShardRecord` 增可选 `labelReward?: number`，`encodeBcShardRecord(sample, extras?)` 透传；人类/教师样本不写该字段。`test/nn-shards.test.ts` 加透传用例。
  - `scripts/export-selfplay-shards.ts`：新增 `SamplingNnPolicy(inner, topK, temperature)`（`--top-k` 默认 1、`--temperature` 默认 1，`temperature=0` 走 argmax）；`--all` 时双方样本都保留并写 `labelReward`；manifest input 增 `:k<k>:t<temp>` 后缀；默认（无 `--all`）仍是只留胜方、不写 reward。
  - `tools/nn/dataset.py`：collate 增 `label_reward`（缺省 0）；`tools/nn/train_bc.py`：`--advantage-scale`（默认 0=普通 CE）、`--reward-baseline`（缺省用 train 的 `labelReward` 均值）→ 加权 CE（权重归一）；并新增最终 epoch 权重 `bc-model-final.json/.pt`（AWR/RL 目标下 val top1 不再代表棋力，不能用它选模型）、`--eval-every 0` 时也落盘（此前不写盘）；report 增 `advantageScale/rewardBaseline/finalEpoch/finalValTop1/artifacts.finalWeights`。
- **数据**：500 局 seed `awr-1`、起始权重 `data/nn/pytorch-bc/bc-model.json`（§5 的 PyTorch BC 56.93% 模型），`--all --top-k 2 --temperature 1`；0 失败 / 1 平 / 499 有效，92,227 样本（train 73,589 / val 18,638），685s。`labelReward` 冒烟 1052 条上 mean 2.29 / std 42.32 / p25 −37 / p50 28 / p75 42（2 人局分差尺度）；train 均值 baseline 0.0292。数据 `data/nn/selfplay-awr-shards/`（manifest.input `selfplay:nn:53c39d65:awr-1:all:k2:t1`，~22MB，gitignored）。
- **训练（af3 A10G）**：`python3 tools/nn/train_bc.py --shards data/nn/selfplay-awr-shards --out data/nn/awr-model --card-table data/nn/card_table.json --init data/nn/pytorch-bc/bc-model.json --advantage-scale 20 --epochs 8 --batch-size 64 --lr 1e-4 --weight-decay 0.01 --seed 1 --device cuda --max-val-batches 0 --patience 0 --cache-shards 0 --eval-every 2` → 1342.9s；val top1（自对弈分布，不是棋力）e2 69.18% / e4 68.46% / e6 69.31% / e8 **70.29%**（best=e8）。注：首轮 `--eval-every 1` 跑出 e1 69.77% / e2 69.18% 后因发现「按 val top1 选型与 AWR 目标冲突」主动中止（日志 `data/nn/awr-logs/train-aborted.log`），补最终权重落盘后重跑。
- **棋力**：`pnpm nn:strength -- --games 200 --opponent champion --seed selfplay-eval-1 --weights data/nn/awr-model/bc-model.json --out data/nn/awr-strength-200.json --out-games data/nn/awr-games-200.jsonl` → **53W119L28F=26.5%**（Wilson 95% [20.87,33.02]；decisions 71,666；mean 15.223ms；约 66.6min）。同种子同 200 局起始 base `pytorch-bc` **50W/147L/3F=25.0%**（Wilson [19.51,31.43]，9.5min）；§2.6 iter1 的 18.0% 打的是 TS 人类 BC 基线 13.5%，不可直接比。逐局配对：仅 AWR 胜 28 / 仅 base 胜 25 / 皆胜 25 / 皆负 122 → exact McNemar two-sided p=0.784；28 个 failure 均为单局步数超 2000 guard（起始基线 3 个）。
- **结论**：AWR 200 局 **53W119L28F=26.5%** 与同种子起始 PyTorch BC 的 25% 相比无显著差异（McNemar p=0.784）， 远低于 ≥80% 上线门槛，**不更新 chushou、不部署**；数据/模型/报告都在 `data/nn/`（gitignored）。

### 2.8 全量人类数据重导出 + 新引擎锁下 PyTorch BC 重训（2026-12-26，未达上线门槛）

- **动机**：`engine.lock.json` 停留在 `5d3b73d`（12-09），与当前 `bgx_seasons` main `1d814bf` 漂移。先跑 `pnpm verify:champion` 200 局（seed-base 200000）确认当前引擎：**191W/9L=95.5%**、avgMargin 79.19、随机 94%、贪心 97%，0 failures → 更新引擎锁。
- **引擎锁**：`commit 1d814bf5d44447ca76cbf6ed2992b184945ca990`、engine.js `5413971f…`、seasons.js `4346b8d7…`、dist 树 `c176f2e6…`；`pnpm check:engine` OK。重导出前用最新人类对局 `g5WNO4Z5` 冒烟（24 样本/24 exact）确认旧锁会写错 fingerprint。
- **数据**：`pnpm bc:export -- --db /var/lib/bgx/bgx.db --sudo --out data/bc/human-samples.jsonl` → **313 局 / 49,981 actions / 48,953 样本**；exact 45,769（93.50%）、payment_only 2,694、forced 490；byPhase draft 5,549 / organize 1,079 / play 42,325；bySplit train 40,752（258 局）/ val 8,201（55 局）；byPlayerCount 2p 47,576 / 3p 361 / 4p 1,016；engineFingerprint `c176f2e6…`。gzip `data/bc/human-samples.jsonl.gz` 184,310,962 字节；`pnpm nn:shards` 重建 28 shard（total 48,953/313，train 40,752/258，val 8,201/55）。
- **同 val 对照**：旧 PyTorch BC 55.07%（4,516/8,201）、heuristic-v3 48.64%（3,989/8,201）。
- **训练（af3 A10G）**：`train_bc.py --shards data/nn/shards --out data/nn/pytorch-bc-human2 --epochs 12 --batch-size 64 --lr 3e-4 --weight-decay 1e-2 --seed 1 --device cuda --max-val-batches 0 --patience 4 --cache-shards 0`，1186.46s；val top1 e1 50.75 / e2 53.96 / e3 55.41 / e4 56.66 / e5 57.16 / e6 57.51 / **e7 57.98**（4,755/8,201；draft 50.15% 489/975、organize 18.78% 37/197、play 60.17% 4,229/7,029）/ e8 57.44 / e9 57.71 / e10 56.72 / e11 57.93；本地 `bc:eval` 复核 57.98%、0 errors。模型 `data/nn/pytorch-bc-human2/bc-model.json`。
- **棋力**：`pnpm nn:strength -- --games 200 --opponent champion --seed selfplay-eval-1 --weights data/nn/pytorch-bc-human2/bc-model.json` → **34W/166L/0D/0F=17.0%**（Wilson 95% [12.43,22.82]；decisions 17,155；mean 5.379ms；153,530ms）。同引擎同种子旧 PyTorch BC `data/nn/pytorch-bc/bc-model.json` 复跑 → **50W/147L/0D/3F=25.0%**（Wilson [19.51,31.43]；W/L/D/F 与旧引擎结果一致）→ 新数据/新锁重训 **val top1 更高但棋力从 25% 降到 17%**。
- **结论**：top1 不是棋力，且新的人类数据重训没有改善（更差）；**不接入 `chushou`、不部署**（chushou 线上仍是 HeuristicPolicyV3 + BGA 先验）。下一步应转向强目标（PPO/策略梯度、胜率或终局分差、自对弈规模化）、混入更多数据，并在人类 val 之外用同引擎同种子固定 A/B 门控；本次 engine.lock 更新值得保留（后续导出 fingerprint 才正确）。

### 2.9 PPO（top-k 行为策略重加权自对弈，2026-12-26，未达上线门槛）

- **动机**：§2.8 结论要求更强训练目标（PPO/策略梯度）。本轮在 af3 实现独立 PyTorch PPO（`tools/nn/train_ppo.py`），不依赖 v3 标签，直接复用 §2.7 的 92,227 条自对弈样本（行为策略 = 旧 PyTorch BC `data/nn/pytorch-bc/bc-model.json`，topK2/temp1，`labelReward` 终局分差）。每个状态固定行为 top-2 支持集，用当前模型在这 2 个候选上的 softmax 与行为 logprob 之比做 PPO-clip surrogate；奖励 = 行动者座位视角归一化终局分差（`--reward score`，亦支持 `mixed`）；价值头复用模型 value 头（MSE）；GAE γ=1、λ=0.95、clip 0.2、entropy 0.01、value coef 0.5、lr 1e-4、batch 128、6 epoch。
- **数据/实现**：`data/nn/selfplay-awr-shards`（train 73,589 / val 18,638；`labelReward` mean 0.0292 / std 57.03；wins 36,281 / draws 846）；`tools/nn/train_ppo.py` 复用 `dataset.py` collate 与 `model.py` 权重；行为 logprob 预计算 topK 2（missed 0，179.18s）。输出 `data/nn/ppo-awr-score/{ppo-model.json,ppo-model-best.json,ppo-report.json}`（af3 `~/seasons-ai` 同产物）。行为 top-2 支持集下 `approx_kl≈0.011`/epoch、clip frac≈8%、value loss 0.455→0.275；val top1（自对弈分布，不是棋力）e1 70.34 / e6 70.26，best e1。
- **棋力**：`pnpm nn:strength -- --games 200 --opponent champion --seed selfplay-eval-1 --weights data/nn/ppo-awr-score/ppo-model.json --out data/nn/ppo-strength-200.json --out-games data/nn/ppo-games-200.jsonl` → **58W/138L/0D/4F = 29.0%**（Wilson 95% [23.15,35.64]；decisions 25,948；mean 9.101ms；677,883ms）。同数据同种子起始 PyTorch BC **25.0%**（50W/147L/3F），AWR 模型 26.5%。4 个 failure 均为 2000 步 guard。逐局配对（A vs 行为基线）：仅 A 胜 34 / 仅基线胜 25 / 皆胜 24 / 皆负 112 → exact McNemar 双侧 **p=0.298**（不显著）。
- **变体 B**（同一数据/初始化/种子；lr 3e-4、8 epoch、entropy 0.02，其余同 A）：af3 1646.22s；val top1 e1 68.46 / e8 **69.26**；approx_kl 0.032-0.043、clip frac 12-16%、value loss 0.377→0.134；对 Genome v3 200 局 **51W/145L/0D/4F = 25.5%**（Wilson 95% [19.96,31.96]；decisions 26,157；mean 9.151ms；690,995ms）。与行为基线 25.0% 的 McNemar **p=0.896**、与 A 的 **p=0.471** → 提高学习率/轮数未带来增益，且低于 A。产物 `data/nn/ppo-awr-lr3e4/`、`data/nn/ppo-lr3e4-{strength-200.json,games-200.jsonl}`。
- **人类 val 复核**（A 模型）：`pnpm bc:eval -- --split val --policy nn --weights data/nn/ppo-awr-score/ppo-model.json` → **54.98%**（4,509/8,201；draft 48.0 / organize 19.29 / play 56.95；85.2s），与行为基线旧 PyTorch BC **55.07%**（4,516/8,201）基本持平 → A 未明显偏离人类动作分布（仅作漂移诊断，不是棋力指标）。
- **结论**：A 比行为基线 +4pp（p=0.298）、B 无提升（p=0.896），均**统计上不显著**，远低于 ≥80% 门槛 → **不部署、不接入、不更新 chushou**。提高 lr/轮数未增益；下一步需更强探索（更高 top-k/温度、更大 batch、多轮自对弈、混合胜率奖励）并固定同引擎同种子 A/B + McNemar 配对检验。

### 2.10 PPO 第二轮：新自对弈数据（行为=PPO A，topK4/temp1.5）+ 混合奖励对照（2026-12-27，未达上线门槛）

- **动机**：§2.9 结论要求更强探索与多轮自对弈。本轮用 A 模型做行为策略，以更大支持集（top-k 4、temp 1.5）生成 600 局自对弈数据，从 A 初始化续训 PPO（`--reward score`）；并用旧 AWR shard 跑 `--reward mixed`（胜率/分差 z-score 均值）对照。
- **数据**：`pnpm selfplay:shards -- --games 600 --seed ppo2-1 --all --top-k 4 --temperature 1.5 --weights data/nn/ppo-awr-score/ppo-model.json --out data/nn/selfplay-ppo2-shards` → **111,006 样本**（train 88,877/480 局、val 22,129/120 局；0 failures/0 draws；winnerSeats 0:289/1:311；avgSteps 185.01；815.27s）；manifest `sampling={topK:4,temperature:1.5}`、`cardPoolHash=53c39d65ee84a871`。行为 logprob 预计算 218.28s（missed 4）。
- **训练（af3 A10G）**：`train_ppo.py --shards data/nn/selfplay-ppo2-shards --out data/nn/ppo-iter2 --init data/nn/ppo-awr-score/ppo-model.json --epochs 6 --batch-size 128 --lr 1e-4 --weight-decay 1e-2 --seed 1 --clip-ratio 0.2 --value-coef 0.5 --entropy-coef 0.01 --reward score`，**1486.48s**；val top1（自对弈分布，不是棋力）e1 62.13 / e2 62.10 / e3 62.19 / e4 62.20 / e5 62.17 / **e6 62.28（best）**；entropy 0.754、approx_kl≈0.006、clip frac 6.9-8.3%、value loss 0.334→0.251。产出 `data/nn/ppo-iter2/{ppo-model.json,ppo-model-best.json,ppo-report.json}`（af3 `~/seasons-ai` 同产物）。
- **棋力**：`pnpm nn:strength -- --games 200 --opponent champion --seed selfplay-eval-1 --weights data/nn/ppo-iter2/ppo-model.json --out data/nn/ppo-iter2-strength-200.json --out-games data/nn/ppo-iter2-games-200.jsonl` → **75W/117L/0D/8F = 37.5%**（Wilson 95% [31.09,44.39]；decisions 33,559；mean 11.273ms；1,240,802ms）；8 failure 均为 2000 步 guard。逐局配对（剔除任一方 failure 的 8 局）：仅 iter2 胜 34 / 仅 PPO A 胜 16 / 皆胜 41 / 皆负 101 → exact McNemar 双侧 **p=0.0153**（对 A 29.0% 显著提升）；对同种子行为基线（旧 PyTorch BC 25.0%，50W/147L/3F）配对：仅新 45 / 仅旧 18 / 皆胜 30 / 皆负 98（剔除 9 局）→ **p=0.0009**。仍远低于 ≥80% 门槛。
- **混合奖励对照（变体 C）**：旧 12-25 AWR shard（92,227 样本）、从 PyTorch BC 初始化、`--reward mixed`（终局分差 z-score 与胜负 z-score 的均值）、其余同 A：af3 **1231.54s**，val top1 e1 **70.28（best）** / e6 70.02；对 Genome v3 200 局 **51W/144L/0D/5F = 25.5%**（Wilson 95% [19.96,31.96]；decisions 27,807；mean 9.842ms；818,792ms）；与行为基线配对 p=0.7877、与 A 配对 p=0.3771 → 无增益。
- **结论**：PPO 第二轮用 A 自己生成的更宽支持集（topK4/temp1.5）数据，棋力从 29.0% 升到 37.5%（vs A p=0.0153、vs 行为基线 p=0.0009），方向明确但离 80% 门槛仍远；混合奖励（旧数据）无增益。**不更新 chushou、不部署**。下一步方向：继续多轮迭代自对弈（每轮用新模型作行为策略）、提高 top-k/温度与数据规模、2p 专项、人类/BGA 数据混训、或换更强训练目标；所有对照保持同引擎同种子 200 局 A/B + McNemar。

## 3. 下一步

1. ~~**M1 特征编码器**~~：已完成（2026-12-19）——`src/nn/{card-table,encoder}.ts` + `scripts/nn_encoder.py` + `scripts/export-nn-card-table.ts`；`test/nn-encoder.test.ts` 对拍 40 个随机 A2 局面（draft/play/choice、2p/4p、含 fairDraftInfo 非空知识）逐字段一致。
2. ~~**M1 模型**~~：已完成（2026-12-20）——`src/nn/model.ts`（TS 前向、权重校验/文件解析）、`scripts/nn_model_ref.py`（Python 标准库参考前向）、`tools/nn/model.py`（PyTorch 训练侧：`NnModel`/`collate`/权重导入导出，本机无 torch 未执行、仅 `py_compile`）、`test/nn-model.test.ts`（参数表与 229,932 计数、权重校验、真实样本形状、6 个真实 A2 样本 + 100 组随机输入 TS↔Python 参考 `<1e-5`）。**性能**：2026-12-20 23:00 优化后 draft forward p50 ≈1.75–1.85ms（≈13.05ms → 约 7×），play 约 2.42ms；`<2ms` 在更长 token 序列仍未达，`organize` 完整决策瓶颈是候选生成（≈48–52ms）。后续优化不改变数值。
3. **M2 BC**：数据/推理管线已完成（2026-12-21）——`pnpm nn:shards`（`src/training/bc-shards.ts`、`scripts/export-nn-shards.ts`、`test/nn-shards.test.ts` 6 例，导出 36,797 样本/246 局到 `data/nn/shards/`，train 30,758 / val 6,039）、`NnPolicy`（`src/nn/policy.ts`）、`bc:eval --policy nn --weights ...`、`tools/nn/dataset.py`（标准库读 shard + `--validate`）、`tools/nn/train_bc.py`（PyTorch 训练：masked CE、val top-1 选最优、导出 `bc-model.json`/`.pt`/report）。**纯 TS 训练已完成**（2026-12-21）：`src/training/nn-trainer.ts` + `scripts/train-bc.ts`，命令：
   - `NODE_OPTIONS=--max-old-space-size=512 pnpm bc:train -- --epochs 8 --patience 3 --max-val-batches 0 --out data/nn`
   - 结果 e4 val top1 **54.64%**（见 §2.3）；模型 `data/nn/bc-model.json`，report `data/nn/bc-model-report.json`；全 val 复测命令 `NODE_OPTIONS=--max-old-space-size=512 pnpm bc:eval -- --split val --policy nn --weights data/nn/bc-model.json --out data/bc/eval-nn.json`。
   - 外部 PyTorch 路线（2026-12-24 已在 af3 实跑）：`python3 tools/nn/train_bc.py --shards data/nn/shards --out data/nn/pytorch-bc --card-table data/nn/card_table.json --epochs 12 --batch-size 64 --lr 3e-4 --weight-decay 1e-2 --seed 1 --device cuda --max-val-batches 0 --patience 4 --cache-shards 0` → best e10 val top1 **56.93%**（draft 49.61% / organize 18.34% / play 59.32%；e12 56.12%），本地 `bc:eval` 复核 56.93%/6039/0 errors；产物 `data/nn/pytorch-bc/{bc-model.json,bc-model.pt,bc-model-report.json}`。
   - 管线冒烟（随机权重，非训练结果）：全 val 6039 样本 0 error、top1 19.64%（draft 31.78% / play 18.39%）、67.9s。
   - **下一步**：①~~对 Genome v3 做 §2.2 棋力评估~~ 已完成（2026-12-22，e4 对 Genome v3 **15.5%**，0 失败，详见 §2.2）；②~~用修好的反向从零重训~~ 已完成（2026-12-23，全 val 54.13%、对 v3 15.3%，无提升，消融见 §2.2）；③~~价值头 + 一层搜索~~ 已试（2026-12-23，人类/ matchup 两个价值头、topK4 confirm-200 14.25% vs base 15.5%，无提升，见 §2.4）；④~~教师自我对弈 BC~~ 已试（2026-12-24，300 局蒸馏 Genome v3；val top1 73.76%，对 v3 1000 局 27.55%，比 15.5% +12pp；但用 v3 当教师与 12-08 裁定冲突，仅探索性诊断、不部署不继续，见 §2.5）；⑤~~NN 自对弈赢家模仿首轮+第二轮~~ 已试（2026-12-24）：不用 v3 标签，NN 自对弈仅学胜方决策；iter1 对 v3 200 局 18.0%（p=0.163）、iter2 17.5%（p=0.243），方向为正但不显著、未达门槛；⑥~~AWR 优势加权自对弈~~ 已试（2026-12-25）：终局分差 `labelReward` 做指数加权 CE（τ=20），500 局 92,227 样本、续训 8 epoch；对 v3 200 局 **53W119L28F=26.5%**（Wilson 95% [20.87,33.02]；decisions 71,666；mean 15.223ms；约 66.6min）（同种子起始 PyTorch BC 25.0%），见 §2.7；⑥b PPO 已试（2026-12-26）：top-2 行为支持 PPO-clip，A 200 局 **58W/138L/4F=29.0%**（同种子行为基线 25.0%，p=0.298，不显著）、变体 B（lr 3e-4/8 epoch）**51W/145L/4F=25.5%**（p=0.896，无提升），见 §2.9；⑥c PPO 第二轮已试（2026-12-27）：新自对弈数据（行为=PPO A，topK4/temp1.5）600 局/111,006 样本，从 A 续训 6 epoch，对 v3 200 局 **75W/117L/0D/8F=37.5%**（vs A 29.0% p=0.0153、vs 行为基线 25.0% p=0.0009），混合奖励变体 C 200 局 25.5% 无增益，见 §2.10；仍待探索：更强训练目标/算法（PPO/策略梯度、胜率目标、置信门控、2-ply/rollout、价值目标、增加人类/BGA 数据、规模与多轮自对弈），先小规模对照；⑦棋力达标才按上线规则更新 chushou（当前不达标，未上线）。
4. ~~**评测脚本接入**~~：已完成（2026-12-21）——`bc:eval` 现覆盖 heuristic-v1 / heuristic-v3 / random / greedy / nn，`--weights` 默认 `data/nn/bc-model.json`。

## 4. 复现与限制

- 评估命令示例：
  - `pnpm bc:eval -- --split val --policy heuristic-v1 --out data/bc/eval-heuristic-v1.json`
  - `pnpm bc:eval -- --split val --policy heuristic-v3 --genome data/evolve-v3/champion.json --out data/bc/eval-heuristic-v3.json`
  - `pnpm bc:eval -- --split val --policy random --out data/bc/eval-random.json`
  - `pnpm bc:eval -- --split val --policy nn --weights data/nn/bc-model.json --out data/bc/eval-nn.json`（随机权重冒烟：`--weights data/nn/random-model.json`）
- `data/` 已被 `.gitignore` 忽略；基线 report JSON 留本机 `data/bc/eval-*.json`，不入库。
- 前向基准：`pnpm nn:bench`（`scripts/nn-bench.ts`，确定性自对弈取 draft/play/organize 各一例；输出 token 数与 forward/decision 的 avg/p50/p90；`--reps` 可调）。
- 本机限制：无 torch/numpy、可用内存约 <1.5G；不并行构建、不做重型训练。纯 TS 训练器单线程约占 1 核 / 250MB 常驻，全量单 epoch（30,758 样本 + 6,039 val）实测约 11–12 分钟。
- **纯 TS 训练命令**：`NODE_OPTIONS=--max-old-space-size=512 pnpm bc:train -- --epochs 8 --patience 3 --max-val-batches 0 --out data/nn`（`--max-val-batches 0` 用全 val；`--init data/nn/bc-model.json` 可继续训练）。产物 `data/nn/bc-model.json` + `data/nn/bc-model-report.json`，随后 `NODE_OPTIONS=--max-old-space-size=512 pnpm bc:eval -- --split val --policy nn --weights data/nn/bc-model.json --out data/bc/eval-nn.json`。2026-12-21 实测单 epoch ≈694s（约 11.6 分钟），5 个 epoch 共 3476.5s。
- **训练器 `player_fc1` 反向 bug（2026-12-21 夜发现并修复）**：`src/training/nn-trainer.ts` 的 player/global 分支对 `${prefix}_fc1` 调 `linearBackward` 时把 `player_fc1` 的 `inDim`（16）误传成 `D`（64），读取 `x[16..63]` 越界得到 `undefined`，乘以梯度产生 NaN；权重行按 `4r+1..4r+3` 变成 NaN，训练越久坏行越多。ReLU 在 TS 实现里把 NaN 当 0，因此前向分数仍有限、e4 的 val 指标有效，但保存的 JSON 里这些行是 `null`，`parseNnModelFile` 读入时报 `invalid data for player_fc1.weight`。
  - 修复：player 分支 `inDim` 改为 `prefix === 'player' ? 16 : D`；`src/nn/model.ts` 的 `assertWeights` 增加逐元素 `Number.isFinite` 校验（非有限立即报错）；`test/nn-trainer.test.ts` 增加 `player_fc1.weight` 索引 40/1000 与 bias 40 的额外梯度用例。
  - 验证：修复后 256 样本训练输出的 JSON 无 null；数值梯度测试全过；全仓 144/145（唯一失败为既有 `candidates.test.ts` v1 snapshot）。
  - e4 模型清洗：`data/nn/bc-model.json` 的 39 个坏行（`player_fc1.weight` 的 16 个权重 + 对应 bias）置 0；ReLU 后与训练时 NaN→0 等价，全 val top1 仍为 54.64%。metadata 记 `postprocess` 与 `deadPlayerFc1Rows`；原始坏文件备份 `/tmp/bc-model-buggy-e4.json`。后续重训应使用已修复的训练器。
- `tools/nn/model.py` 与 `tools/nn/train_bc.py` 依赖 `torch>=2.1`，本机只做过 `python3 -m py_compile`/`--dry-run`（`dataset.py` 为纯标准库）；首次在训练环境使用前先跑 `model.py` CLI 与 `scripts/nn_model_ref.py` 对拍（同一 fixture 输入/输出格式），并先 `dataset.py --validate` 检查 shard。`tools/nn/model.py` 的 card mean/max 池化已修正为使用经过全部 transformer 层后的 token（与 TS/`nn_model_ref.py` 对齐）。
- M2 训练复测模板（外部 PyTorch）：`python3 tools/nn/train_bc.py --shards data/nn/shards --out data/nn --card-table data/nn/card_table.json --epochs 12 --batch-size 64` → 回传 `data/nn/bc-model.json` → `NODE_OPTIONS=--max-old-space-size=512 pnpm bc:eval -- --split val --policy nn --weights data/nn/bc-model.json --out data/bc/eval-nn.json`。
- M1 模型对拍 fixture 生成沿用 `test/nn-encoder.test.ts` 的 `collectFixtureSamples` + `encodeSample`；真实样本 6 个（3 draft/3 play）、随机合成 100 组，容差 1e-5。
- 权重文件 JSON 结构 `{version, cardPoolHash, config, metadata, parameters:{name:{shape,data}}}`；`buildNnModelFile()` 用 float32 写出，`parseNnModelFile()` 校验参数名/形状/长度。

## 5. 外部训练机 af3（夜间可用）

- 2026-12-24 16:15 主人配置：本机 `ssh af3`（~/.ssh/config，用户 `qyfu2`）可登录；**晚间可用、白天不要挤占**（优先 23:00 / 04:00 班）。
- 规格：NVIDIA A10G 24GB、16 vCPU、62GB 内存、1TB 盘（约 424GB 空闲）、Amazon Linux 2023；无 sudo。
- **环境（2026-12-24 23:00 班已装好）**：系统 Python 3.9.20；放弃 micromamba env（conda-forge 下载挂起已删）；`python3 -m ensurepip --user` 后从清华镜像装：
  - `python3 -m pip install --user -i https://pypi.tuna.tsinghua.edu.cn/simple torch==2.5.1 numpy`
  - 结果 **torch 2.5.1+cu124（CUDA 12.4）、numpy 2.0.2**；`python3 -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"` → `2.5.1+cu124 True NVIDIA A10G`。
  - 注意 pypi.org 官方与 `download.pytorch.org/whl/cu121` 在此机很慢（~72KB/s），用清华镜像（~9.7MB/s）；torch 官方默认 wheel 即 CUDA 版。
- 同步：别 `rsync ./`（`alpha_seasons.tar.bz2` 等历史大文件很慢）；只传需要的：`rsync -a tools scripts src test package.json tsconfig.json tsconfig.runtime.json vitest.config.ts data/nn/{card_table.json,shards,bc-model.json,random-model.json,model-parity-fixture.json} af3:seasons-ai/`（`model-parity-fixture.json` 用 `pnpm nn:parity-fixture` 生成，见下）。
- 对拍（2026-12-24 实跑）：`pnpm nn:parity-fixture`（`scripts/export-nn-parity-fixture.ts`，3 draft + 3 play 真实 A2 样本，`data/nn/model-parity-fixture.json`，sha256 `4bbd27f7…`）；在 af3 上：
  - `python3 scripts/nn_model_ref.py --input data/nn/model-parity-fixture.json --output /tmp/ref.json`（纯 stdlib，2.6s）
  - `python3 tools/nn/model.py --input data/nn/model-parity-fixture.json --output /tmp/torch.json --dtype float64`（1.7s）
  - 比较 `results[*].output` 逐字段：float64 `worst_diff = 0`（6/6 案例完全一致），float32 最差 1.92e-7，cardPoolHash `53c39d65ee84a871`。
  - 本次修了 `tools/nn/model.py` 的 reference 4D 广播 bug（`ref_counts` 形状 (B,A,1)，原 `torch.where(ref_counts.unsqueeze(-1)>0,...)` 与 (B,A,D) 广播成 (B,A,A,D) 致 `RuntimeError: Tensors must have same number of dimensions: got 3 and 4`，去掉 `.unsqueeze(-1)`）。
- 数据校验：`python3 tools/nn/dataset.py --validate data/nn/shards` 通过（val 6,039：draft 774 / organize 169 / play 5,096；2p 6,039；exact 5,646 / forced 56 / payment_only 337）。
- **PyTorch BC 训练（2026-12-24 23:00 班，af3 GPU）**：
  - 修复 `NnBcDataset` 默认 LRU `cache_size=2` 在随机顺序训练时每 batch 重解压/解析几乎所有 shard 的问题：`dataset.py` `cache_size<=0` 表示缓存全部；`train_bc.py` 新增 `--cache-shards`（默认 0）。修后全量单 epoch ≈70s（修复前 >10 分钟连 1 epoch 都跑不完）。
  - 命令：`python3 tools/nn/train_bc.py --shards data/nn/shards --out data/nn/pytorch-bc --card-table data/nn/card_table.json --epochs 12 --batch-size 64 --lr 3e-4 --weight-decay 1e-2 --seed 1 --device cuda --max-val-batches 0 --patience 4 --cache-shards 0`（af3 约 985s）。
  - 结果：best **e10 val top1 56.93%**（3438/6039；draft 49.61% / organize 18.34% / play 59.32%），e12 56.12%；本地 `NODE_OPTIONS=--max-old-space-size=512 pnpm bc:eval -- --split val --policy nn --weights data/nn/pytorch-bc/bc-model.json --out data/nn/pytorch-bc/eval-val.json` 复核 56.93%（0 errors）；超 TS 训练器 e4 54.64%（+2.3pp，但远低于棋力门槛，只说明 PyTorch 路线可复现/可提速）。
  - 续训对照（`--init data/nn/pytorch-bc/bc-model.json --epochs 8 --patience 4`，从 e10 权重）：best e2 **57.03%**（3444/6039），本地 `bc:eval` 复核一致；产物 `data/nn/pytorch-bc-cont/`。
  - 棋力（56.93% 模型，seed `confirm-200`、v2+draftInfo，对 Genome v3 100 局，`--out-games`）：**28W/71L/1F=28.0%**（Wilson [20.14,37.49]；1 failure 为单局步数超 2000 guard；mean 7.702ms）；与 e4 同种子前 100 局（12W/88L）配对：仅旧胜 8 / 仅新胜 24、exact McNemar **p=0.007**。仍远低于 ≥80% 门槛 → 不接入 chushou、不部署。
  - 产物：`data/nn/pytorch-bc/{bc-model.json,bc-model.pt,bc-model-report.json,train.log}`（gitignored，本机与 af3 各一份）。
- 约束：af3 无 sudo；白天不使用（只做必要轻量查询），大训练与安装放夜间。
- af3 有时会关机；`ssh` 连不上时跳过，不反复重试/不尝试唤醒，改用本机小规模实验，并在工作日志记一笔。
