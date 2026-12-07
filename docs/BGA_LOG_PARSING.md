# BGA Seasons game log 完整解析

本文讲 `alpha_seasons` 归档里 BoardGameArena（BGA）四季物语对局的 **完整** JSON 解析：
不只 draft，还包括选骰、能量/水晶/召唤等级、召唤/激活、弃牌、计分、终局和撤销。
目标是把原始日志变成可复现的时间线和对局摘要，而不是把 BGA 动作直接当成 BGX 的
合法动作。

- 参考实现：`scripts/bga_full_parse.py`（单局完整解析）
- 批量导入：`scripts/bga_import.py`（只写紧凑 games/draft NDJSON）
- 数据规模与模型：`docs/BGA_DATA.md`

> 原始归档 `alpha_seasons.tar.bz2` 1.2GB，解压后约 5.09GiB。
> **不要整包解压**；用 tar 的 bz2 流逐文件读，只写你需要的小体积文件。

## 1. 文件形状

一个 game log 通常长这样：

```json
{
  "status": 1,
  "data": {
    "players": [
      {"id": 85094746, "name": "KuanChiang", "color": "#b4df4d"},
      {"id": 96894717, "name": "Lssaw", "color": "#f79a06"}
    ],
    "logs": [
      {
        "channel": "/player/p96894717",
        "packet_id": 1,
        "data": [
          {"type": "newCardChoice", "args": {"cards": [{"id": "14", "type": "210"}]}}
        ]
      },
      {
        "channel": "/table/t671396076",
        "packet_id": 2,
        "data": [
          {"type": "firstPlayer", "args": {"player_id": 96894717, "player_name": "Lssaw"}}
        ]
      }
    ]
  }
}
```

注意：

- 顶层不一定是 `data.logs`；导出格式有几种外壳。稳妥做法是递归找第一个同时含
  `logs: list` 和 `players: list` 的对象，见 `find_game()`。
- `players[].id` 可能是数字或字符串；内部统一转字符串比较。
- `logs` 必须按数组顺序处理；`packet_id` 只是包序号，不要拿它当唯一时间轴。
- 每个 packet 的 `data` **可能是 list，也可能直接是单个 dict**；两种都要处理。
- 一个事件可能缺 `args`、`args` 不是 dict，或字段为 `null`；解析器必须容错。
- `channel` 决定可见性：
  - `/table/t<matchId>`：公开事件；
  - `/player/p<playerId>`：私有事件，只对该玩家可见；
  - 其他 channel：保留但通常忽略。

## 2. 事件通用结构

```json
{
  "uid": "68200438e56a1",
  "type": "summon",
  "log": "${player_name} summons a ${card_name} for ${cost}",
  "args": {
    "player_id": "85094746",
    "player_name": "KuanChiang",
    "card": {"id": "28", "type": "211", "location": "hand", "location_arg": "85094746"},
    "fromOtus": false,
    "counters": {"...": "..."}
  }
}
```

- `type` 是稳定字段，**逻辑只依赖 `type` + `args`**。
- `log` 是本地化模板，可能是空串或英文模板，不要拿它做判断（唯一例外是终局
  `simpleNode` 的 `wins!`，见第 5 节）。
- `args.player_id` 经常是字符串，`players[].id` 可能是数字；统一转字符串。
- `args.card` 是这一局里的**实例**，有 `id`（实例 id）和 `type`（卡牌 type id）。
  映射 BGX 牌 id 用 `type`，不是 `id`。
- `args.counters`、`args.i18n` 只是展示/统计辅助，通常可忽略。

## 3. 全事件目录

下面是一局真实日志里出现的 39 种事件（按用途分组）。不是每种都必须参与状态重建，
但解析器应当能识别/跳过，而不是遇到未知类型就崩。

### 3.1 流程、时间与元信息

| 事件 | 典型 args | 用途 |
|---|---|---|
| `simpleNote` | `log` | 卡池列表等提示，跳过 |
| `gameStateChange` | `name`, `action`, `active_player`, `reflexion.total` | 阶段/当前行动者；`reflexion.total` 是当前总分 |
| `gameStateMultipleActiveUpdate` | player id 列表 | 多人同时行动/结算 |
| `wakeupPlayers` | — | UI 唤醒，跳过 |
| `updateReflexionTime` | `player_id`, `delta`, `max` | 剩余思考时间，跳过 |
| `updateCardCount` | `count`（id→手牌数） | 验证手牌数量，不能反推具体手牌 |
| `undoRestorePoint` | `player_name` | 撤销；严格重建状态时要回滚或标记 |
| `simpleNode` | `log`, `args.player_name` | 终局 `wins!` |

### 3.2 draft

| 事件 | channel | 典型 args | 用途 |
|---|---|---|---|
| `newCardChoice` | player | `cards[]` | 当前可见牌堆 |
| `pickPowerCard` | player | `card.type`, `card.location`, `fromChoice` | 本次选牌 |
| `placeMyInLibrarynew` | player | `player_id`, `cards[]`, `year` | 放入图书馆/draft 结束 |
| `removeFromChoice` | player | `card` | 从候选移除，需同步维护可见包 |
| `pickPowerCards` | player | `cards[]`, `fromLibrary` | 从 library2/3 选牌，**不是 draft** |
| `keepPowerCard` | table | `player_id` | 保留 power card |
| `pickLibraryCards` | table | — | 从图书馆抽牌 |

### 3.3 骰子

| 事件 | 典型 args | 用途 |
|---|---|---|
| `newDices` | `dices[]`（`id`, `face`, `season`, `player`） | 新骰面/骰池 |
| `chooseDie` | `player_id`, `die`, `die_type` | 选骰；`die_type` 是 BGA 骰类型，不是卡牌 id |

### 3.4 能量、水晶、召唤等级、储备

| 事件 | 典型 args | 用途 |
|---|---|---|
| `gainEnergy` | `player_id`, `energy_type`, `card_id` | 获得能量；`energy_type` 1..4 |
| `discardEnergy` | `player_id`, `nbr` | 弃掉 N 个能量 |
| `resourceStockUpdate` | `player_id`, `delta` | 资源库存变化；保留原始 delta |
| `placeEnergyOnCard` | `player_id`, `card_id`, `energy_type` | 把能量放到卡上 |
| `removeEnergyOnCard` | `player_id`, `card_id`, `energy_type` | 从卡上取回能量 |
| `cursedTreatise` | `player_id`, `card_name` | 弃掉全部能量 |
| `reserveSizeChange` | `player_id`, `reserve_size` | 储备上限变化 |
| `transmutationPossible` | `player_id`, `card_name` | 本回合可晶化 |
| `incInvocationLevel` | `player_id`, `old`, `new`, `nbr` | 召唤等级（gauge）提升 |

### 3.5 卡牌行动与结算

| 事件 | 典型 args | 用途 |
|---|---|---|
| `summon` | `player_id`, `card.type`, `fromOtus` | 召唤（打出）一张牌 |
| `active` | `player_id`, `card.type` | 激活场上牌的能力 |
| `discard` | `player_id`, `card_id` | 弃手牌/牌 |
| `discardFromTableau` | `player_id`, `card_name`, `sacrified` | 牺牲/移除场上牌 |
| `ravenCopy` | `player_id`, `card_id`, `card_type`, `name` | 复制/锁定目标；`card_type` 可能是 `"41;217"` 这种复合值 |
| `removeLock` | `card_id` | 解锁 |
| `score` | `player_id`, `card_name`, `points` | 卡牌得分（现场累计） |
| `winPoints` | `player_id`, `energies`, `points` | 晶化得分 |
| `simulationPoints` | `simulationPoints`, `transmutationPossible` | 私有模拟分，通常跳过 |

### 3.6 终局计分

| 事件 | 典型 args | 用途 |
|---|---|---|
| `updateScores` | `scores`（id→分数） | 当前总分（累计覆盖） |
| `cristalsScore` | `playerId`, `points` | 水晶终局分 |
| `rawCardsScore` | `playerId`, `points` | 牌面终局分 |
| `eogCardsScore` | `playerId`, `points` | 终局额外牌分 |
| `scoreAdditionalActions` | `playerId`, `points` | 额外行动分 |
| `tokenScore` | `playerId`, `points` | token 分 |
| `scoreAfterEnd` | `playerId`, `points` | 终局总分 |
| `playerPickPowerCard` | `player_id`, `card_name` | 公开回显；不要和私有 `pickPowerCard` 重复计数 |

> 注意 `playerId` 是驼峰，其他事件大量用 `player_id`。终局计分这一段必须两种都读。

## 4. 从事件流重建对局状态

事件流是权威；下面这些状态是**解析时顺手维护的摘要**，不是 BGA 服务端的完整 state。

### 4.1 时间与行动者

```python
if t == "timeProgression":
    month = max(month, int(args.get("month", 0)))
    year  = max(year,  int(args.get("year", 0)))
elif t == "gameStateChange":
    if args.get("active_player") is not None:
        active = str(args["active_player"])
elif t == "gameStateMultipleActiveUpdate":
    active_players = [str(x) for x in args]  # args 本身就是列表
```

- `month` 从 0 开始，`timeProgression` 给推进后的月；取 `max` 防止乱序/重复。
- `firstPlayer` 一局会出现多次（每年轮换）；**只取第一条**作为初始先手。
- `gameStateChange` 数量很大（示例局 791 次），不要把它当动作；只看
  `active_player`/`reflexion.total`/`name` 等字段。

### 4.2 分数

```python
if t == "updateScores":
    for pid, value in args["scores"].items():
        scores[str(pid)] = int(value)       # 值可能是字符串
elif t == "scoreAfterEnd":
    final[str(args["playerId"])] = int(args["points"])
```

- `updateScores` 是累计分，后出现的覆盖前面的。
- 终局分用 `scoreAfterEnd` 或最后一组 `updateScores`；两者不一致时以
  `scoreAfterEnd` 为准，并把 `cristalsScore/rawCardsScore/...` 保留为拆分。
- 赢家：最后一个 `simpleNode` 的 `log` 含 `wins!`，`args.player_name` 是名字；
  重名时用最终分数兜底。

### 4.3 能量、水晶、gauge、储备

```python
if t == "gainEnergy":
    energy_gain[pid][str(args.get("energy_type"))] += 1
elif t == "discardEnergy":
    energy_discard[pid] += int(args.get("nbr", 0))
elif t == "placeEnergyOnCard":
    energy_on_card[pid] += 1
elif t == "removeEnergyOnCard":
    energy_on_card[pid] -= 1
elif t == "cursedTreatise":
    energy_discard[pid] += energy_balance[pid]  # 全部弃掉，具体数量需自己维护
elif t == "incInvocationLevel":
    gauge[pid] = max(gauge[pid], int(args.get("new", 0)))
elif t == "reserveSizeChange":
    reserve[pid] = int(args.get("reserve_size", 0))
elif t == "winPoints":
    transmute_points[pid] += int(args.get("points", 0))
```

- `energy_type` 只保证是 BGA 的 1..4；不要未经验证就映射成 BGX 的
  water/air/fire/earth。先按原始 type 统计，校准后再映射。
- `gainEnergy` 有时没有 `energy_type`（从卡面/骰面来的展示事件），保留空键并单独计数。
- `resourceStockUpdate` 的 `delta` 是数组/字符串混合，别假设它是整数。
- `cristalsScore` 是终局总水晶分，不等于 `winPoints` 的累加（可能有额外加成）。

### 4.4 场面上的牌

```python
if t == "summon":
    played[pid].append(card_type(args["card"]))
elif t == "discardFromTableau":
    # args["sacrified"] 是卡名，不是 type；要按 card_name 或 card_id 关联
    ...
elif t == "active":
    activations[pid].append(card_type(args["card"]))
```

- `summon`/`active` 的 `card.type` 可直接映射 BGX。
- `discard`/`discardFromTableau` 的 `card_id`/`card_name` 不一定是 type；
  需要建 `card_id → type` 或按名字表关联，不能直接当 BGX id。
- `ravenCopy` 的 `card_type` 可能是 `"41;217"` 这样的复合字符串，按 `;` 拆开。
- `removeLock` 只给 `card_id`，需要之前的 `summon`/`ravenCopy` 维护映射。

### 4.5 draft（完整对局的一部分）

BGA draft 是“每个玩家看到自己的包，选一张后传递”，不是从一个公共大牌堆连续抽。
每个玩家维护：

```python
draft = {pid: []}      # 已选，按 pick 顺序
avail = {pid: []}      # 最近一次 newCardChoice 的 type 列表
open  = {pid: True}    # placeMyInLibrarynew 后 False
```

处理 `pickPowerCard`：

```python
card = args["card"]
loc = card.get("location")
is_pick = (args.get("fromChoice") and loc == "choice") or loc == "nextchoice"
if is_pick and open[pid] and len(draft[pid]) < 9:
    draft[pid].append({"card": bgx_id(card["type"]), "bgaType": card["type"],
                       "pack": [bgx_id(t) for t in avail[pid]]})
```

- 前 8 次是普通 `location == "choice"`；第 9 次通常是 `"nextchoice"`。
- 只数 `choice` 会漏约 24% 的第 9 pick；完整局 2 人 × 9 = 18 pick。
- `pickPowerCard` **不只 draft**：卡牌效果也会选牌。必须同时检查 `fromChoice`、
  `card.location`、`open` 和 9 张上限；示例局 `pickPowerCard` 出现 32 次，真正
  draft pick 只有 18 次。
- `pickPowerCards`（复数）是 library2/3 选牌，不是 draft。
- `removeFromChoice` 要从当前可见包里移除对应实例，否则后续 pick 的 `pack` 会脏。
- `placeMyInLibrarynew` 后不要再收该玩家的 pick；仍以 9 张上限兜底。

## 5. 完整时间线输出

`scripts/bga_full_parse.py` 的输出结构：

```json
{
  "game": "671396076",
  "players": [
    {"id": "85094746", "name": "KuanChiang", "seat": 0, "score": 194, "winner": true,
     "draft": [{"card": 30, "bgaType": "210", "pack": [30, 8]}],
     "summons": [{"player": "85094746", "card": 28, "bgaType": "211", "month": 2}],
     "activations": [{"player": "85094746", "card": 4, "bgaType": "4", "month": 5}],
     "energyGain": {"1": 4, "2": 7, "4": 3},
     "energyDiscard": 2, "energyOnCard": 3, "gaugeMax": 15, "reserveSize": 10,
     "cardPoints": 95, "transmutePoints": 41,
     "finalBreakdown": {"cristalsScore": "99", "rawCardsScore": 95, "scoreAfterEnd": "194"}}
  ],
  "winner": "KuanChiang",
  "firstPlayer": "96894717",
  "firstSeat": 1,
  "months": 12,
  "year": 3,
  "scores": {"85094746": 194, "96894717": 175},
  "eventCounts": {"summon": 32, "active": 18, "chooseDie": 36},
  "events": [
    {"seq": 1, "channel": "player", "channelPlayer": "96894717",
     "type": "newCardChoice", "month": 0, "year": 1, "player": null, "args": {}},
    {"seq": 4, "channel": "player", "channelPlayer": "85094746",
     "type": "pickPowerCard", "month": 0, "year": 1, "player": null,
     "cardType": "204", "cardId": "63", "args": {}}
  ]
}
```

- `events[]` 保留原始顺序，`seq` 从 1 开始；`args` 是原始参数，便于二次分析。
- `month/year` 是事件发生时的快照；`player` 优先取 `args.player_id`，没有则为 null。
- 只想看摘要时用 `--no-events`，输出会小很多。
- 每局带完整 `args` 约 0.7–1MB；**不要把 5,955 局的全量 events 都落盘**（约 4–6GB）。

## 6. BGA type id → BGX printed id

同一套 95 张，但 BGA `type` 分块编号。按块映射，95/95 覆盖：

| BGA type | BGX id |
|---|---|
| 1..50 | 1..50 |
| 101..120 | 51..70（减 50） |
| 201..221 | 71..91（减 130） |
| 222 | 222（Replica） |
| 301..303 | 94, 93, 92（`395 - t`） |

```python
def bgx_id(bga_type):
    t = int(bga_type)
    if 1 <= t <= 50:   return t
    if 101 <= t <= 120: return t - 50
    if 201 <= t <= 221: return t - 130
    if t == 222:       return 222
    if 301 <= t <= 303: return 395 - t
    return None
```

不要按英文名匹配（有 8 处别名，如 Dice→Die、Replicator→Replica）。遇到 `None`
要记录 `unmappedBgaTypes`，不要静默丢弃。

## 7. 流式读取

```python
import tarfile, json

def iter_json_members(archive):
    with tarfile.open(archive, "r|bz2") as tf:   # r|bz2 才是流式
        for m in tf:
            if not m.isfile() or not m.name.endswith(".json"):
                continue
            if "/game_log/" not in m.name:
                continue
            f = tf.extractfile(m)
            if f is not None:
                yield m.name, f

for name, f in iter_json_members("alpha_seasons.tar.bz2"):
    try:
        raw = json.load(f)
        rec = parse_full(raw, fallback_id=name)
    except Exception as exc:
        print("skip", name, exc)   # 单个坏日志不能中断全量
```

`r|bz2` 顺序流不能 seek；遍历一遍约 250 秒、峰值 RSS 约 40MB。不要先解压
（5.09GiB，根分区很容易被写满）。

## 8. 解析完整性检查

每局至少校验：

- `len(players) == 2`（当前 Seasons 数据；3–4 人另写分支）；
- 完整 draft：两个玩家各 9 pick，共 18；
- `winner` 能在 `players` 里找到（按名字，重名用分数）；
- `scores` 非空，`scoreAfterEnd` 与 `updateScores` 末值一致（不一致时记录）；
- `months > 0`；`eventCounts` 里 `summon`/`active` 非空；
- `bgx_id` 无未映射，或把未映射 type 记入报告；
- 事件序号连续、没有解析异常。

## 9. 常见坑

| 症状 | 原因 | 处理 |
|---|---|---|
| `no logs/players found` | 损坏/空导出 | 跳过并记路径，不中断全量 |
| 只有 8 pick | 漏了 `nextchoice` | 接受 `location == "nextchoice"` |
| pick 数过多 | 效果选牌被当成 draft | 检查 `fromChoice`/`location`/`open`/9 张上限 |
| `pickPowerCard` 重复 | 私有事件 + 公开回显 | 只从 `/player` 的 `pickPowerCard` 计数 |
| 分数是字符串 | BGA JSON 习惯 | `int(v)`，失败则记录 |
| 赢家找不到 | `simpleNode` 只有名字 | 用 `scoreAfterEnd` 兜底 |
| 先手取错 | `firstPlayer` 每年重复 | 只取第一条 |
| 终局拆分缺失 | 用了 `player_id` 而终局是 `playerId` | 两种键都读 |
| 能量元素映射错 | 未校准 `energy_type` | 先按 1..4 统计，别直接当 BGX 元素 |
| 卡牌 id 全错 | 把 BGA type 当 BGX id | 按第 6 节分块映射 |
| 磁盘被写满 | 整包解压/存全量 events | 流式读；单局按需；摘要用 `--no-events` |

## 10. 复现

```bash
cd /home/squid/DSH_workspace/bgx-seasons-ai

# 单局完整解析（先解出一个 JSON；或从 tar 里按 game id 取）
python3 scripts/bga_full_parse.py --file /tmp/671396076.json \
  --out /tmp/full-671396076.json

# 直接从 tar 取一局（流式扫描到匹配文件即停）
python3 scripts/bga_full_parse.py --archive alpha_seasons.tar.bz2 \
  --game-id 671396076 --no-events --out /tmp/summary-671396076.json

# 批量紧凑导入（games/draft NDJSON，不含全量 events）
python3 scripts/bga_import.py --out-dir data/bga

# 单文件调试
python3 scripts/bga_import.py --file /tmp/671396076.json
```

参考：`docs/BGA_DATA.md` 有数据规模、模型与 A2 评估；`docs/DRAFT.md` 有 draft
独立决策机的因果/牌流口径。
