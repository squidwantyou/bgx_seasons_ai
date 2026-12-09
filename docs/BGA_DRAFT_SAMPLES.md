# BGA DraftSample：从原始日志重建可训练的轮抽样本

> 目标：把 BGA 的 2 人轮抽日志转成 **BGX 卡牌 id 空间**里逐 pick 的监督样本，
> 供行为克隆 / 先验模型使用。不是把 BGA 全动作序列搬进 BGX——两边的卡效、骰面、
> 阶段细节不同，全动作重放不可行；轮抽是其中唯一能逐 pick 对齐的部分。
>
> 生成脚本：`scripts/bga_draft_samples.py`（约 4 分钟，流式读 `alpha_seasons.tar.bz2`，峰值内存 <100MB）。

## 1. 为什么不直接用旧的 `data/bga/draft.ndjson`

旧文件（107,118 条）有三个结构性问题：

1. **第 9 pick 的包取错**：第 9 次是从对手第 8 轮剩下的 1 张里选（`nextchoice`），
   旧逻辑拿的是上一张 `newCardChoice`，包大小和内容都不对。
2. **空包覆盖**：卡牌效果也会发 `newCardChoice`（空/非轮抽包），旧逻辑用最后一条覆盖，
   产生空包或错包。
3. **未处理 `removeFromChoice`**：效果从可见包里移走牌后，旧包仍包含它。

因此新数据集从原始事件流重建，不复用旧 `draft` 字段。

## 2. 重建规则

对每一局（仅 2 人）：

1. **第 1 轮**：本人第一条非空 `newCardChoice.cards` 即初始 9 张包。
2. **第 r 轮（2..9）**：
   - 优先使用本人本轮 `newCardChoice` 快照：大小必须正好 `10-r`，且包含本人所选牌；
   - 否则用「对手第 r-1 轮的包 − 对手第 r-1 轮选走的牌」推导；
   - 第 9 轮同样推导，得到对手第 8 轮剩下的 1 张。
3. **第 9 pick 的 `nextchoice`**：先缓存，等对手第 8 pick 落定后再解析；不提前消费。
4. **效果选牌**：`pickPowerCard` 的 `location=="choice"` 且 `fromChoice==true` 仍可能是
   卡牌效果；若所选牌不在本轮包里，视为非轮抽 pick，忽略而不是判整局失败。
5. **`removeFromChoice`**：从本人当前挂起的包里删掉该实例。
6. **整局校验**：每人恰好 9 pick；每轮包大小 `9..1`；`chosen ∈ pack`；uid ∈ 1..94；
   `owned` 长度 = `pos-1`。任一不满足则丢弃整局。
7. **去重**：同一 game id 可能在压缩包里被多个账号目录重复下载；只保留第一份。
8. **流一致性检查**：推导链与本人快照不一致时，`flowOk=false`（通常是效果改包），
   但该行仍保留——快照是本人当时真正看到的包。

输出为 NDJSON，每行一个 pick；一局 18 行（2 人 × 9）。

## 3. 字段

```json
{"game":"674842902","player":"89976621","seat":0,"first":true,
 "pos":1,"pack":[56,89,61,11,27,56,51,82,29],"chosen":27,"chosenBga":"27",
 "owned":[],"dupTypes":true,"ownedDup":false,"packOwnedOverlap":false,
 "bgxCompatible":false,"flowOk":true,
 "win":false,"score":139,"oppScore":206,"year":4,"months":12}
```

| 字段 | 含义 |
|---|---|
| `game` / `player` / `seat` | BGA game id、玩家 id、座位 0/1 |
| `first` | 是否先手 |
| `pos` | 第几 pick（1..9） |
| `seq` | 该 pick 在 BGA 原始日志里的事件序号（第 9 pick 保留 `nextchoice` 事件的序号） |
| `pack` | 本轮可见包，BGX uid（1..94），保持 BGA 展示顺序 |
| `chosen` | 所选牌的 BGX uid |
| `chosenBga` | 原始 BGA type 字符串，便于回溯 |
| `owned` | 此前已选牌，按选择顺序，BGX uid |
| `dupTypes` | 包内出现重复 uid（BGA 允许同 type 多张） |
| `ownedDup` | 所选牌与此前 `owned` 重复 |
| `packOwnedOverlap` | 包里含已拥有的牌 |
| `bgxCompatible` | 以上三者全为 false：包与 owned 都是 BGX 单副本牌池可表示的 |
| `flowOk` | 推导链与快照一致；false 表示效果改过包，行本身仍有效 |
| `win` / `score` / `oppScore` | 终局胜负与分数；同分时双方 `win=false`，可用 `score==oppScore` 识别（全量 4 局） |
| `year` / `months` | 终局年份 / 月数 |

## 4. 数据规模（2026-12-09 全量）

| 项 | 值 |
|---|---|
| 压缩包 JSON 文件 | 7,999 |
| 去重后 game id | 5,300 |
| 完整 2 人轮抽局 | **4,928** |
| 总样本 | **88,704**（4,928 × 18） |
| 每人每位置 | 9,856 |
| strict（`bgxCompatible=true`） | **68,242 行 / 4,909 局** |
| 含重复 type 的局 | 1,882 |
| 含 owned 重复的局 | 1,810 |
| 流不一致的局 | 284 |
| 输出 | `data/bga/draft_samples.ndjson` 26MB、`draft_samples_strict.ndjson` 20MB、`draft_samples_summary.json` |

丢弃原因（事件计数，非局数）：

| 原因 | 次数 | 说明 |
|---|---:|---|
| `duplicate_game` | 2,699 | 同一 game id 的重复下载副本，去重跳过 |
| `duplicate_pack_type` | 11,052 | 包内重复 type，不是错误，行保留并标记 |
| `flow_mismatch` | 312 | 效果改包导致推导链不一致，行保留、局标记 |
| `missing_pack` | 299 | 对手前一轮 pick 缺失，无法推导；该局通常不完整 |
| `ignored_not_in_pack` | 167 | 效果选牌被正确忽略 |
| `incomplete_player` | 18 | 不足 9 pick |
| `no_logs` / `bad_json` | 283 / 71 | 没有对局日志 / JSON 损坏 |

## 5. 重复牌与 BGX 兼容性

BGA 牌池的**定义**是 95 张唯一卡，但实际对局里同一 type 可以出现多张实例（不同 instance id）：
包里可能有两张同 type，玩家也可能选到一张自己已经有的 type。BGX 的牌池是单副本，
所以：

- `data/bga/draft_samples.ndjson`：全部 88,704 行，带三个重复标记；
- `data/bga/draft_samples_strict.ndjson`：只保留 `bgxCompatible=true` 的 68,242 行，
  包与 owned 都是单副本，可直接对应 BGX 的 94 张牌池。

做 BGX 行为克隆时**默认用 strict**；全量文件用于分析人类偏好、或者做「重复副本」的消融。
`flowOk=false` 的行在 strict 里仍可能存在（若包本身单副本）；它们来自效果改包，
单行监督仍有效，但不要拿它做序列级重放。

## 6. 训练用法

- **切分**：按 `game` 做 80/20，同一局不跨集；2 人局，先手可由 `first` 控制。
- **输入**：`pack`（9..1 张）、`owned`、双方资源/时间等（来自 BGX 状态，不在本文件里）。
- **输出**：`chosen` 在 `pack` 上的 94 类 masked softmax；不要把 `owned` 里的牌列为候选。
- **baseline**：先验模型（Bradley–Terry / 条件 logit）在 holdout 的 top-1 约 57%，
  这是神经网络要超过的下限。
- **不要**把本文件当全动作数据：它只覆盖 draft；summon/activate/支付等仍需 BGX 引擎轨迹。

## 7. 复现

```bash
# 全量（约 4 分钟）
python3 scripts/bga_draft_samples.py

# 小样本冒烟（前 100 局完整）
python3 scripts/bga_draft_samples.py --limit 100 \
  --out /tmp/ds.ndjson --strict-out /tmp/ds-strict.ndjson --summary /tmp/ds.json
```

脚本内置输出校验：包大小、`chosen ∈ pack`、uid 范围、`owned` 长度、每玩家 9 行；
任一不满足直接抛错，不会写出半成品。

解析逻辑的离线单元测试（不需要压缩包）：

```bash
cd scripts && python3 test_bga_draft_samples.py -v
```
