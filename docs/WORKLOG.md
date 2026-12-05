# WORKLOG

- 2026-12-05 16:47 · 建立 `bgx-seasons-ai` 项目并定稿 `docs/SPEC.md` · 用户决定采用 A3（A2 进程内训练 + A1 真协议验证），要求完整技术选型/路线图/开发规范供新 session 开工；硬约束是不改 BGX / bgx_seasons · 已写 README、SPEC、WORKLOG；项目目录由 `bgx-ai` 更名为 `bgx-seasons-ai`。
- 2026-12-05 16:52 · P0 脚手架 · 写 errors/types/logger/rng/config/engine-lock + check-engine/smoke 与 5 组测试；`engine.lock.json` 锁定 commit `5e36259a`、dist 树 `84a0b3df` · 结果：typecheck 通过、18 tests 全过、`check:engine` OK、`smoke` OK。教训：上游 `exports.types` 指 `src/*.ts`，tsc 的 `paths` 必须指 dist `.d.ts`，而 tsx 要用 `tsconfig.runtime.json` 清空 paths，否则运行时找不到 `seasons`。
- 2026-12-05 17:01 · P1 A2 最小循环 · view-only `actorOf` + `generateCandidates`（draft/organize/dice/end-turn + 11 种 choice 最小合法应答）+ `runA2Game` + `scripts/a2.ts` / `a2-coverage.ts` · 结果：seed `a2:0..999` 跑 1000 局 **0 失败**、18.3s、胜 497/478、平 25、平均 125.19 步（最长 164）；同 seed 的 state/trace 哈希一致；300 局覆盖探针只触发 `energy_swap`/`card_list`/`branch`，其余 8 种 choice 未覆盖，P3 需定向构造。当前 play 阶段只 `end-turn`，符合 P1 范围。
