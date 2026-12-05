/**
 * 冒烟：配置 → 引擎锁 → setup 二人局 → 非法动作被拒 → 合法轮抽。
 * 不依赖网络/数据库，用来确认“当前引擎还能被我们驱动”。
 */
import { seasons } from '@bgx/seasons/server/engine';
import type { SeasonsAction } from '@bgx/seasons/protocol/seasons';
import { loadConfig } from '../src/config.js';
import { assertEngineLock } from '../src/contract/engine-lock.js';
import { describeError } from '../src/errors.js';
import { createLogger } from '../src/logger.js';
import { createRng } from '../src/rng.js';

const config = loadConfig();
const logger = createLogger({ level: config.logLevel, base: { component: 'smoke' } });

function must<T>(value: T | undefined, message: string): T {
  if (value === undefined) throw new Error(message);
  return value;
}

async function main(): Promise<void> {
  const lock = await assertEngineLock(`${process.cwd()}/engine.lock.json`, config.engineDir);
  logger.info('engine lock ok', { packageVersion: lock.packageVersion, commit: lock.commit });

  const rng = createRng('smoke:seasons:2p:1');
  const state = seasons.setup(2, { pool: 'standard' }, rng);
  const view = seasons.view(state, 0, true);
  if (view.phase !== 'draft') throw new Error(`开局应为 draft，实际 ${view.phase}`);
  if (view.playerCount !== 2) throw new Error(`应为 2 人局，实际 ${String(view.playerCount)}`);
  const me = must(view.players[0], '缺少 0 号玩家');
  if (me.draftHand === null || me.draftHand.length !== 9) {
    throw new Error(`轮抽手牌应为 9 张，实际 ${String(me.draftHand?.length ?? 'null')}`);
  }

  const illegal: SeasonsAction = { type: 'summon', cardUid: 1 };
  const illegalResult = seasons.reduce(state, 0, illegal, { now: 0, rng: createRng('smoke:illegal') });
  if (illegalResult.ok) throw new Error('draft 阶段 summon 本应被拒绝，却成功了');
  logger.info('illegal action rejected as expected', {
    code: illegalResult.code,
    message: illegalResult.message,
  });

  const card = must(me.draftHand[0], '轮抽手牌为空');
  const picked: SeasonsAction = { type: 'draft-pick', cardUid: card.u };
  const pickedResult = seasons.reduce(state, 0, picked, { now: 0, rng: createRng('smoke:pick') });
  if (!pickedResult.ok) {
    throw new Error(`合法轮抽被拒：${pickedResult.code} ${pickedResult.message}`);
  }
  if (pickedResult.state.actionSeq <= state.actionSeq) {
    throw new Error('动作后 actionSeq 未增长');
  }
  const after = seasons.view(pickedResult.state, 0, true);
  logger.info('draft pick ok', {
    cardUid: card.u,
    draftRound: after.draftRound,
    pickedThisSeason: after.pickedThisSeason.length,
    actionSeq: pickedResult.state.actionSeq,
  });
  process.stdout.write('SMOKE OK\n');
}

main().catch((error: unknown) => {
  const info = describeError(error);
  logger.error('smoke failed', { error: info });
  process.exitCode = 1;
});
