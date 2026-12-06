# 把 v3 引擎部署到 chushou

## 产物

- `src/chushou/engine-entry.ts`：纯决策入口，输入 `SeasonsGameView` + genome 参数，
  输出协议动作；不读权威 state、不读对手隐藏牌。
- `scripts/build-chushou-engine.ts`：esbuild 打包 `engine.mjs`，并把 champion 的
  `params` 拆成 `genome.json`。
- 输出目录默认 `../chushou/src/games/seasons`。

```bash
pnpm build:chushou-engine
# 或
pnpm build:chushou-engine --out-dir /path/to/chushou/src/games/seasons
```

`engine.mjs` 每次换代码都要重新打包；`genome.json` 可以独立替换，chushou 适配器
每 3 秒检查 mtime 热加载，先写临时文件再 rename 可避免读到半个 JSON。

## chushou 侧的约束

- `createRoomRequest` 固定 `{pool:'standard', extensions:['base']}`，对应 v3 的 95 张基础牌。
- 只对 `brain.actorOf(view.game) === seat` 的视图调用 `decide`；不是自己行动时返回 null。
- 动作由服务端裁决；适配器不缓存权威状态。
- `engine.mjs` 是生成物，不要手改；chushou 的 `src/games/seasons/README.md` 有同样说明。

## 换 genome 的验收

1. 替换 `genome.json`，看日志出现 `四季 genome 已加载：<id>`；
2. 用测试账号加入等待中的公开房，确认能开局、能行动、无 `bad_action`；
3. 跑完一局后确认 5s 内重开新房；
4. `npm test`（chushou）与 `pnpm test`（本仓库）都过。
