# 如何解析 BGA Seasons 的 game log

本文讲 `alpha_seasons` 归档里 BoardGameArena（BGA）四季物语对局 JSON 的解析方法。
目标是把原始日志变成**紧凑、可复现、可对齐 BGX** 的记录，而不是把 BGA 动作直接当成
BGX 的合法动作。实现参考：`scripts/bga_import.py`。

> 原始归档在 `alpha_seasons.tar.bz2`（1.2GB，解压后约 5.09GiB）。
> **不要整包解压**；用 tar 的 bz2 流逐文件读，只写小体积 NDJSON。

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
  `logs: list` 和 `players: list` 的对象，见下面的 `find_game()`。
- `players[].id` 是数字或字符串都可能出现；内部统一转成字符串比较。
- `logs` 必须按数组顺序处理。`packet_id` 是包序号，但不要拿它当唯一时间轴。
- 每个 packet 的 `data` **可能是 list，也可能直接是单个 dict**；两种都要处理。
- `channel` 决定可见性：
  - `/table/t<matchId>`：公开事件，所有玩家都能看到；
  - `/player/p<playerId>`：私有事件，只对该玩家可见；解析时要把 channel 里的
    `playerId` 和事件里的 `player_id` 区分开。

## 2. 事件目录（Seasons）

只解析需要的类型，其余忽略；不要依赖 `log` 字段（它是本地化模板，且经常是空串）。

| 事件 | channel | 关键 args | 用途 |
|---|---|---|---|
| `newCardChoice` | player | `cards[]`（每张有 `type`/`id`/`location`） | 当前可见牌堆 |
| `pickPowerCard` | player | `card.type`, `card.location`, `fromChoice` | 本次选牌 |
| `placeMyInLibrarynew` | player | — | 该玩家 draft 结束 |
| `summon` | table | `player_id`, `card.type` | 召唤记录/节奏 |
| `active` | table | `player_id`, `card.type` | 激活记录/节奏 |
| `chooseDie` | table | `player_id`, `die_type` | 骰子选择统计 |
| `timeProgression` | table | `month`, `year`, `seasonChanged` | 月/年推进 |
| `updateScores` | table | `scores`（id→分数，值可能是字符串） | 当前/终局分 |
| `firstPlayer` | table | `player_id`, `player_name` | 初始先手 |
| `simpleNode` | table | `log`, `args.player_name` | 终局 `wins!` |
| `discardEnergy` | table | `player_id`, `nbr` | 弃能量统计 |

`summon` 的 `card` 通常在 `hand`，`active` 的 `card` 通常在 `tableau`；两者都用
`card.type` 映射到 BGX 牌 id，不要用 `card.id`（那是这一局里的实例 id）。

## 3. draft 的状态机

BGA 的 draft 不是“从同一个大牌堆里连续抽 9 张”，而是每轮每个玩家拿到一个可见包，
选一张后把剩余包传给对手。日志里因此会看到：

1. 每个玩家收到 `newCardChoice`，`args.cards` 是**该玩家当前可见的包**；
2. 每个玩家（或机器人）发 `pickPowerCard`，`args.card` 是选中的牌；
3. 下一轮再收到新的 `newCardChoice`；
4. 第 9 次比较特殊：最后剩 2 张，选 1 张，`card.location` 为 `"nextchoice"`；
5. 最后 `placeMyInLibrarynew`，该玩家 draft 完成。

导入时对每个玩家维护三个状态：

```python
draft = {pid: []}          # 已选牌，按 pick 顺序
avail = {pid: []}          # 最近一次 newCardChoice 的牌 type 列表
open  = {pid: True}        # placeMyInLibrarynew 后置 False
```

处理 `pickPowerCard` 的条件：

```python
card = args["card"]
loc = card.get("location")
is_pick = (args.get("fromChoice") and loc == "choice") or loc == "nextchoice"
if is_pick and open[pid] and len(draft[pid]) < 9:
    draft[pid].append({
        "card": bgx_id(card["type"]),
        "bgaType": card["type"],
        "pack": [bgx_id(t) for t in avail[pid]],
        "rawPack": list(avail[pid]),
    })
```

**常见坑：**

- 只数 `fromChoice && location == "choice"` 会漏掉第 9 pick（约 24% 的玩家只有 8 pick）。
  必须同时接受 `location == "nextchoice"`。
- `pickPowerCard` **不只用于 draft**：有些卡效果也会让玩家从手里/牌堆选牌。必须同时检查
  `fromChoice`、`card.location`、该玩家是否还在 draft（`open` 且未满 9 张）；否则会把
  效果选牌混进 draft。示例局里 `pickPowerCard` 出现 32 次，但真正的 draft pick 是 18 次。
- `newCardChoice` 里可能混有 `location` 不是 `choice` 的牌；只把 `cards[]` 当可见包，
  不要拿它反推对手手牌。
- 第 9 pick 的 `card` 有时不在最近一次 `pack` 里（BGA 的 `nextchoice` 展示方式不同）；
  这类行要标记/剔除，不要硬塞进 top-1 benchmark。当前导入器统计到 4,651 条，主要是 pos9。
- `placeMyInLibrarynew` 之后不要再收该玩家的 pick；有时它出现在最后一次 pick 前，
  所以状态机要同时用 `open` 和“最多 9 张”兜底。
- 一局完整 draft 是 **2 人 × 9 pick = 18 条**；不是 18 条就说明日志不完整或解析漏了。

## 4. BGA type id → BGX printed id

两边是同一套 95 张，但 BGA 的 `type` 是分块编号，不能按名字匹配（英文名有 8 处别名）。
按块映射，95/95 全覆盖：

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

遇到 `None` 不要静默丢弃：记到 `unmappedBgaTypes`，并保留原始 `bgaType`，否则以后
卡池变动时很难发现。

## 5. 胜负、分数、先手

- **胜负**：最后一个 `simpleNode` 的 `log` 形如
  `End of game : ${player_name} wins!`，`args.player_name` 是赢家名字。
  用名字找 `players[].id`；如果重名，改用最终分数兜底。
- **分数**：`updateScores.args.scores` 是 id→分数的字典，值可能是字符串；每次覆盖，
  最后一份就是终局分。部分日志还会在 `gameStateChange.args.reflexion.total` 里出现总分。
- **先手**：`firstPlayer` 事件在一局里会出现多次（每年轮换）。只取**第一条**作为
  “初始先手”；不要取最后一条。
- `timeProgression.args.month/year` 是推进后的值；取 `max` 作为本局到达的最深月/年。

## 6. 流式读取（不整包解压）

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
        rec = parse_game(raw, fallback_id=name)
    except Exception as exc:
        # 单个坏日志不能中断全量导入
        print("skip", name, exc)
        continue
```

`r|bz2` 是顺序流，不能 seek；遍历一遍约 250 秒、峰值 RSS 约 40MB。不要先解压到磁盘
（5.09GiB，根分区很容易被写满）。

## 7. 推荐输出

### 7.1 一局一行：`games.ndjson`

```json
{
  "game": "671396076",
  "path": "alpha_seasons/.../671396076.json",
  "players": [
    {"id": "85094746", "name": "KuanChiang", "seat": 0, "score": 194,
     "winner": true, "picks": [30, 8, 14], "picksBga": ["210", "4", "48"],
     "draftComplete": true}
  ],
  "winner": "KuanChiang",
  "firstPlayer": "96894717",
  "firstSeat": 1,
  "months": 12,
  "year": 3,
  "scores": {"85094746": 194, "96894717": 175},
  "summons": [{"player": "85094746", "card": 28, "bgaType": "211", "month": 2}],
  "activates": [{"player": "96894717", "card": 14, "bgaType": "210", "month": 2}],
  "dice": {"114": 36},
  "draft": {
    "85094746": [{"card": 30, "bgaType": "210", "pack": [30, 8, 14], "rawPack": ["210", "4", "48"]}]
  },
  "tableEvents": {"summon": 32, "active": 18},
  "playerEvents": {"newCardChoice": 20, "pickPowerCard": 32}
}
```

### 7.2 一条 pick 一行：`draft.ndjson`

```json
{"game":"671396076","player":"85094746","seat":0,"pos":1,
 "card":30,"pack":[30,8,14],"win":true}
```

`pos` 从 1 开始，最多 9。做 benchmark 时按 `game` 的 CRC32 做 80/20 切分，避免同一局
的包跨 train/test。

## 8. 最小解析器骨架

```python
def find_game(raw):
    """兼容几种 BGA 导出外壳，返回 (logs, players)。"""
    seen = set()
    def walk(obj, depth=0):
        if depth > 6 or id(obj) in seen:
            return None
        seen.add(id(obj))
        if isinstance(obj, dict):
            if isinstance(obj.get("logs"), list) and isinstance(obj.get("players"), list) and obj["players"]:
                return obj["logs"], obj["players"]
            for v in obj.values():
                got = walk(v, depth + 1)
                if got:
                    return got
        elif isinstance(obj, list):
            for v in obj:
                got = walk(v, depth + 1)
                if got:
                    return got
        return None
    return walk(raw)

def events(packet):
    data = packet.get("data")
    if isinstance(data, list):
        yield from (e for e in data if isinstance(e, dict))
    elif isinstance(data, dict):
        yield data
```

其余按第 2–5 节的表实现即可。建议每局至少校验：

- `len(players) == 2`（当前 Seasons 数据是二人局；遇到 3–4 人另写分支）；
- `len(draft[pid]) <= 9`，完整局 == 9；
- `bgx_id` 返回值不为 `None`，或记录未映射；
- `winner` 能在 `players` 里找到；
- `months > 0`、`scores` 非空。

## 9. 常见问题

| 症状 | 原因 | 处理 |
|---|---|---|
| `no logs/players found` | 损坏日志/空导出 | 跳过并记路径，不中断全量 |
| 只有 8 pick | 漏了 `nextchoice` | 接受 `location == "nextchoice"` |
| `pickPowerCard` 重复/过多 | 效果选牌或回放重发 | 用 `fromChoice`/`location` + `open` + 9 张上限过滤 |
| 分数是字符串 | BGA 的 JSON 习惯 | `int(v)`，失败则跳过 |
| 赢家找不到 | `simpleNode` 只给名字、重名 | 用最终分数兜底 |
| 先手取错 | `firstPlayer` 每轮都发 | 只取第一条 |
| 卡牌 id 全错 | 直接拿 BGA type 当 BGX id | 按第 4 节分块映射，不按名字 |
| 磁盘被写满 | 整包解压 | 用 `r|bz2` 流式，只写 NDJSON |

## 10. 复现

```bash
cd /home/squid/DSH_workspace/bgx-seasons-ai

# 单文件调试（先解出一个小文件）
python3 scripts/bga_import.py --file /tmp/671396076.json

# 全量流式导入：写 data/bga/{games,draft}.ndjson + summary.json
python3 scripts/bga_import.py --out-dir data/bga

# 只跑前 20 个日志做烟测
python3 scripts/bga_import.py --out-dir /tmp/bga-smoke --limit 20
```

参考：`docs/BGA_DATA.md` 有数据规模、模型与 A2 评估结果；`docs/DRAFT.md` 有 draft
独立决策机的因果/牌流口径。
