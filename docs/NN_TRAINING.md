# NN 训练接线：训练框架与评估口径（T9.21）

> 2026-12-21 · 状态：**评估口径已落地**（`pnpm bc:eval`），**训练框架已定案**（外部 PyTorch；
> 本机无 torch/numpy、只有 3.7G 内存，不装重型依赖）。**M0 φ_rule 16 维已完成并对拍**；**M1 特征/token 编码器（TS + Python 镜像）已完成并对拍**；**M1 模型（TS 前向 + Python 参考对拍 + PyTorch 训练侧）已完成、前向性能已优化**；**M2 数据/推理管线已落地**（shard 导出 `pnpm nn:shards`、`NnPolicy` + `bc:eval --policy nn`、`tools/nn/{dataset,train_bc}.py`）；**实际训练需在有 torch 的外部环境执行**（本机未跑，下一班接手训练）。

## 0. 现阶段产物

| 项 | 位置 | 说明 |
|---|---|---|
| BC 样本 v2 | `data/bc/human-samples.jsonl.gz` | 246 局 / 36,797 样本；train 30,758 / val 6,039（按 match 哈希 80/20，整局不跨集） |
| 样本 schema | `src/training/bc-export.ts` | `metadata{sampleVersion,generatorVersion,engineFingerprint,matchId,seat,seq,split,playerCount}`、`phase`、`view`、`draftInfo`、`candidates`、`humanAction`、`humanIndex`、`matchKind`、`forced` |
| 离线评估 | `src/training/bc-eval.ts` + `scripts/eval-bc.ts`（`pnpm bc:eval`） | 在 held-out 样本上算 top-1，按 phase / playerCount / matchKind / split 汇总；只看 `view+draftInfo+candidates` |
| φ_rule 16 维 | `src/nn/phi-rule.ts` + `test/phi-rule.test.ts` | `computePhiRule(view,seat,action)` / `phiRule(...)` 返回 `{phi, exact}`；200 随机局面对拍通过 |
| M1 token 编码器 | `src/nn/card-table.ts` + `src/nn/encoder.ts` + `scripts/nn_encoder.py` + `test/nn-encoder.test.ts` | `encodeState`/`encodeAction`/`encodeSample`；词表/95 张卡静态 20 维、动态 16 维；TS 与 Python 对拍 40 个随机 A2 局面（draft/play/choice、2p/4p）逐字段一致 |
| 卡表快照 | `data/nn/card_table.json`（`pnpm nn:card-table`，gitignored） | Python 训练侧读的词表/卡表；`cardPoolHash=53c39d65ee84a871`（2026-12-19）；hash 变化即训练缓存作废 |
| M1 模型 | `src/nn/model.ts` + `scripts/nn_model_ref.py` + `tools/nn/model.py` + `test/nn-model.test.ts` | TS 前向（权重校验/前向/权重文件解析）；Python 标准库参考前向；PyTorch 训练侧（`NnModel`、`collate`、权重导入导出，本机无 torch 未执行）；实测 **229,932** 参数 |
| M2 shard | `src/training/bc-shards.ts` + `scripts/export-nn-shards.ts`（`pnpm nn:shards`）+ `test/nn-shards.test.ts` | 36,797 样本/246 局 → `data/nn/shards/`（train 30,758 / val 6,039；按 match 聚合不跨分片，卡池 hash 写入 manifest；gitignored） |
| M2 训练侧 | `tools/nn/dataset.py` + `tools/nn/train_bc.py` | `dataset.py` 仅标准库（读 shard + `--validate`）；`train_bc.py` 需 torch（masked cross-entropy，按 val top-1 早停/存最优，导出 `bc-model.json` + `.pt` + report）；本机只做 `py_compile` 与 `--dry-run` |
| M2 推理接线 | `src/nn/policy.ts` + `scripts/eval-bc.ts` | `NnPolicy` + `pnpm bc:eval -- --policy nn --weights data/nn/bc-model.json`；随机权重全 val 冒烟：6039 样本 0 error、top1 19.64%、67.9s |
| 模型规格 | `docs/seasons-ai-nn-architecture.md`（在 `bgx_seasons/docs/games/`） | 架构稿 base 224,852 参数、φ_rule 16 维、token 编码、FiLM、双线性打分头 |
| 设计稿 | `docs/seasons-ai-nn-design.md`（在 `bgx_seasons/docs/games/`） | v0.2 裁定稿 |

## 1. 训练框架（定案）

- **框架：PyTorch 2.x（CPU 或 GPU 均可）**，在外部机器/独立环境跑；本机只做数据导出、编码契约、TS 前向与离线评估。
- **不在本机装**：本机 3.7G 内存，`python3` 无 `torch`/`numpy`；训练环境要求 `torch>=2.1`、`numpy`（可选 GPU）。
- 训练目录计划（M1 建）：`tools/nn/`（`dataset.py` / `model.py` / `train_bc.py` / `eval.py`），与 TS 仓同仓库、同卡表 hash；模型结构按架构稿 §3–§6。**实际参数量 229,932**（`nnModelParameterCount()` 与 PyTorch `parameter_count()` 一致）：架构稿 224,852 与实现的差异来自 effectKeys 词表 95 行（94+1 unknown）、卡 id 嵌入 96 行、token_type/region 各 8 行×64 维、FiLM 2×2,048 参数、static/dynamic 线性层偏置，以及架构稿个别行算术误差；以代码与权重文件为准。编码器镜像按本仓库既有约定放在 `scripts/nn_encoder.py`（CLI 读 `--card-table` / `--input`），卡表快照用 `pnpm nn:card-table` 导出到 `data/nn/card_table.json`。
- **数据契约**：BC 样本原样作为训练输入；编码器是唯一共享契约——TS 推理侧与 Python 训练侧必须实现同一套特征/ token 编码（架构稿 §4/§5）。训练脚本不读引擎内部状态，只读样本的 `view + draftInfo + candidates + φ_rule`。
- **shard 契约**（M2，已落地）：`scripts/export-nn-shards.ts` 读 BC v2 样本，按 match 聚合、整局不跨 shard，写 `data/nn/shards/{train,val}-{五位数}.jsonl.gz` + `manifest.json`（`version:1`、`encoderVersion:1`、`cardPoolHash`、`totals`、`splits.{train,val}.{samples,matches,shards[]}`）。每条 record 为 `src/training/bc-shards.ts` 的 `BcShardRecord{version,encoderVersion,cardPoolHash,phase,matchId,seat,seq,split,playerCount,matchKind,humanIndex,state,actions}`，`state`/`actions` 是 `src/nn/encoder.ts` 的 `NnEncodedState`/`NnEncodedAction`（含 `phi`）；val 不参与训练/早停选型。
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

### 2.3 基线（2026-12-18，val 6,039 条，2p）

命令：`NODE_OPTIONS=--max-old-space-size=512 pnpm bc:eval -- --split val --policy <name> [--genome data/evolve-v3/champion.json]`

| 策略 | 整体 top-1 | draft (774) | organize (169) | play (5,096) |
|---|---:|---:|---:|---:|
| random-legal-v1 | 19.84% | 34.11% | 1.18% | 18.29% |
| heuristic-v1 | 39.49% | 37.34% | 8.88% | 40.84% |
| heuristic-v3（champion） | **48.17%** | **49.35%** | 5.92% | **49.39%** |

按 matchKind（heuristic-v1 / v3）：exact 39.66% / 49.10%，payment_only 42.43% / 39.47%，forced 5.36% / 7.14%。
（champion genome：`data/evolve-v3/champion.json`，`draftPrior` 默认 true。）

**NN 目标**：M2 的 BC 模型 val top-1 应显著高于 heuristic-v3 的 48.17%（draft/play 分别对比），同时棋力门槛按 §2.2。

## 3. 下一步

1. ~~**M1 特征编码器**~~：已完成（2026-12-19）——`src/nn/{card-table,encoder}.ts` + `scripts/nn_encoder.py` + `scripts/export-nn-card-table.ts`；`test/nn-encoder.test.ts` 对拍 40 个随机 A2 局面（draft/play/choice、2p/4p、含 fairDraftInfo 非空知识）逐字段一致。
2. ~~**M1 模型**~~：已完成（2026-12-20）——`src/nn/model.ts`（TS 前向、权重校验/文件解析）、`scripts/nn_model_ref.py`（Python 标准库参考前向）、`tools/nn/model.py`（PyTorch 训练侧：`NnModel`/`collate`/权重导入导出，本机无 torch 未执行、仅 `py_compile`）、`test/nn-model.test.ts`（参数表与 229,932 计数、权重校验、真实样本形状、6 个真实 A2 样本 + 100 组随机输入 TS↔Python 参考 `<1e-5`）。**性能**：2026-12-20 23:00 优化后 draft forward p50 ≈1.75–1.85ms（≈13.05ms → 约 7×），play 约 2.42ms；`<2ms` 在更长 token 序列仍未达，`organize` 完整决策瓶颈是候选生成（≈48–52ms）。后续优化不改变数值。
3. **M2 BC**：数据/推理管线已完成（2026-12-21）——`pnpm nn:shards`（`src/training/bc-shards.ts`、`scripts/export-nn-shards.ts`、`test/nn-shards.test.ts` 6 例，导出 36,797 样本/246 局到 `data/nn/shards/`，train 30,758 / val 6,039）、`NnPolicy`（`src/nn/policy.ts`）、`bc:eval --policy nn --weights ...`、`tools/nn/dataset.py`（标准库读 shard + `--validate`）、`tools/nn/train_bc.py`（PyTorch 训练：masked CE、val top-1 选最优、导出 `bc-model.json`/`.pt`/report）。**本机无 torch，训练尚未执行**；在有 torch 的外部环境跑：
   - `pnpm nn:shards -- --input data/bc/human-samples.jsonl.gz --out data/nn/shards`
   - `python3 tools/nn/dataset.py --validate data/nn/shards`
   - `python3 tools/nn/train_bc.py --shards data/nn/shards --out data/nn --card-table data/nn/card_table.json --epochs 12 --batch-size 64`
   - 回传 `data/nn/bc-model.json` 后：`NODE_OPTIONS=--max-old-space-size=512 pnpm bc:eval -- --split val --policy nn --weights data/nn/bc-model.json --out data/bc/eval-nn.json`，对比 §2.3 的 48.17% baseline；再按 §2.2 做棋力评估。
   - 管线冒烟（已完成，随机权重，非训练结果）：全 val 6039 样本 0 error、top1 19.64%（draft 31.78% / play 18.39%）、67.9s。
4. ~~**评测脚本接入**~~：已完成（2026-12-21）——`bc:eval` 现覆盖 heuristic-v1 / heuristic-v3 / random / greedy / nn，`--weights` 默认 `data/nn/bc-model.json`。

## 4. 复现与限制

- 评估命令示例：
  - `pnpm bc:eval -- --split val --policy heuristic-v1 --out data/bc/eval-heuristic-v1.json`
  - `pnpm bc:eval -- --split val --policy heuristic-v3 --genome data/evolve-v3/champion.json --out data/bc/eval-heuristic-v3.json`
  - `pnpm bc:eval -- --split val --policy random --out data/bc/eval-random.json`
  - `pnpm bc:eval -- --split val --policy nn --weights data/nn/bc-model.json --out data/bc/eval-nn.json`（随机权重冒烟：`--weights data/nn/random-model.json`）
- `data/` 已被 `.gitignore` 忽略；基线 report JSON 留本机 `data/bc/eval-*.json`，不入库。
- 前向基准：`pnpm nn:bench`（`scripts/nn-bench.ts`，确定性自对弈取 draft/play/organize 各一例；输出 token 数与 forward/decision 的 avg/p50/p90；`--reps` 可调）。
- 本机限制：无 torch/numpy、可用内存约 <1.5G；不并行构建、不做重型训练。
- `tools/nn/model.py` 与 `tools/nn/train_bc.py` 依赖 `torch>=2.1`，本机只做过 `python3 -m py_compile`/`--dry-run`（`dataset.py` 为纯标准库）；首次在训练环境使用前先跑 `model.py` CLI 与 `scripts/nn_model_ref.py` 对拍（同一 fixture 输入/输出格式），并先 `dataset.py --validate` 检查 shard。
- M2 训练复测模板：`python3 tools/nn/train_bc.py --shards data/nn/shards --out data/nn --card-table data/nn/card_table.json --epochs 12 --batch-size 64` → 回传 `data/nn/bc-model.json` → `NODE_OPTIONS=--max-old-space-size=512 pnpm bc:eval -- --split val --policy nn --weights data/nn/bc-model.json --out data/bc/eval-nn.json`。
- M1 模型对拍 fixture 生成沿用 `test/nn-encoder.test.ts` 的 `collectFixtureSamples` + `encodeSample`；真实样本 6 个（3 draft/3 play）、随机合成 100 组，容差 1e-5。
- 权重文件 JSON 结构 `{version, cardPoolHash, config, metadata, parameters:{name:{shape,data}}}`；`buildNnModelFile()` 用 float32 写出，`parseNnModelFile()` 校验参数名/形状/长度。
