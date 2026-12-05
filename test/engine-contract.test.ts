import { describe, expect, it } from 'vitest';
import { seasons } from '@bgx/seasons/server/engine';
import type {
  SeasonsAction,
  SeasonsCardView,
  SeasonsGameView,
  SeasonsPlayerView,
} from '@bgx/seasons/protocol/seasons';
import { createRng } from '../src/rng.js';

function must<T>(value: T | undefined, message: string): T {
  if (value === undefined) throw new Error(message);
  return value;
}

function openGame(seed: string): { view: SeasonsGameView; state: ReturnType<typeof seasons.setup> } {
  const state = seasons.setup(2, { pool: 'standard' }, createRng(seed));
  return { state, view: seasons.view(state, 0, true) };
}

function seat(view: SeasonsGameView, index: number): SeasonsPlayerView {
  return must(view.players[index], `缺少 ${index} 号玩家`);
}

/** 本人的轮抽手牌；为 null 说明视图没有下发给这个座位。 */
function draftHandOf(view: SeasonsGameView, index: number): SeasonsCardView[] {
  const hand = seat(view, index).draftHand;
  if (hand === null) throw new Error(`${index} 号玩家的轮抽手牌不可见`);
  return hand;
}

describe('seasons 引擎契约', () => {
  it('二人局开局：draft、各 9 张轮抽手牌、牌堆隐藏', () => {
    const { view } = openGame('contract:base');
    expect(view.phase).toBe('draft');
    expect(view.playerCount).toBe(2);
    const me = seat(view, 0);
    expect(me.draftHand).toHaveLength(9);
    expect(me.hand).toEqual([]);
    expect(me.draftHandCount).toBe(9);
    // 对手的轮抽手牌与手牌不可见（运行时可能是 null 或 undefined）
    expect(seat(view, 1).draftHand ?? null).toBeNull();
    expect(seat(view, 1).hand).toBeNull();
  });

  it('同 seed 的初始视图完全一致', () => {
    const a = openGame('contract:determinism');
    const b = openGame('contract:determinism');
    expect(JSON.stringify(a.view)).toBe(JSON.stringify(b.view));
    expect(a.state.rngSeed).toBe(b.state.rngSeed);
  });

  it('不同 seed 的洗牌不同', () => {
    const a = openGame('contract:seed-a');
    const b = openGame('contract:seed-b');
    const idsA = draftHandOf(a.view, 0).map((card) => card.i).join(',');
    const idsB = draftHandOf(b.view, 0).map((card) => card.i).join(',');
    expect(idsA).not.toBe(idsB);
  });

  it('draft 阶段非法动作被拒绝，合法轮抽推进 actionSeq', () => {
    const { state, view } = openGame('contract:actions');
    const illegal: SeasonsAction = { type: 'summon', cardUid: 1 };
    const rejected = seasons.reduce(state, 0, illegal, { now: 0, rng: createRng('reject') });
    expect(rejected.ok).toBe(false);

    const card = must(must(draftHandOf(view, 0)[0], '手牌为空'), '手牌为空');
    const action: SeasonsAction = { type: 'draft-pick', cardUid: card.u };
    const accepted = seasons.reduce(state, 0, action, { now: 0, rng: createRng('accept') });
    expect(accepted.ok).toBe(true);
    if (!accepted.ok) return;
    expect(accepted.state.actionSeq).toBe(state.actionSeq + 1);
    const after = seasons.view(accepted.state, 0, true);
    expect(after.draftPickedThisRound).toContain(0);
    expect(after.players[0]?.draftPicked).toBe(true);
  });

  it('非当前玩家不能行动', () => {
    const { state, view } = openGame('contract:wrong-seat');
    const card = must(must(draftHandOf(view, 0)[0], '手牌为空'), '手牌为空');
    const result = seasons.reduce(
      state,
      1,
      { type: 'draft-pick', cardUid: card.u },
      { now: 0, rng: createRng('wrong-seat') },
    );
    expect(result.ok).toBe(false);
  });
});
