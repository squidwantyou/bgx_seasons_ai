import { describe, expect, it } from 'vitest';
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';
import { createRng } from '../src/rng.js';
import { actorOf } from '../src/engine/actor.js';
import { generateCandidates } from '../src/policy/candidates.js';

function deepFreeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') {
    for (const item of Object.values(value as Record<string, unknown>)) deepFreeze(item);
    Object.freeze(value);
  }
  return value;
}

/** 用「第一个候选」把局面推到指定阶段，保证 golden 可复现。 */
function reachPlay(seed: string): SeasonsState {
  let state = seasons.setup(2, { pool: 'standard' }, createRng(seed));
  let seq = 0;
  while (state.phase !== 'play' && !seasons.finished(state)) {
    const actor = actorOf(state);
    if (actor === null) throw new Error('actorOf returned null');
    const view = seasons.view(state, actor, true);
    const candidates = generateCandidates(view, actor);
    const action = candidates[0];
    if (!action) throw new Error(`no candidates at ${state.phase}`);
    const reduced = seasons.reduce(state, actor, action, {
      now: 0,
      rng: createRng(`${seed}:${seq + 1}`),
    });
    if (!reduced.ok) throw new Error(`illegal ${reduced.code}: ${reduced.message}`);
    state = reduced.state;
    seq += 1;
  }
  return state;
}

/** 继续推进 play，直到出现可召唤的候选（第一个 play 局面通常还没能量）。 */
function reachSummonable(seed: string): { actor: number; candidates: ReturnType<typeof generateCandidates> } {
  let state = reachPlay(seed);
  let seq = 0;
  for (let step = 0; step < 400; step += 1) {
    if (seasons.finished(state)) break;
    const actor = actorOf(state);
    if (actor === null) break;
    const candidates = generateCandidates(seasons.view(state, actor, true), actor);
    if (candidates.some((action) => action.type === 'summon')) return { actor, candidates };
    const action = candidates[0];
    if (!action) break;
    const reduced = seasons.reduce(state, actor, action, {
      now: 0,
      rng: createRng(`${seed}:play:${seq + 1}`),
    });
    if (!reduced.ok) throw new Error(`illegal ${reduced.code}: ${reduced.message}`);
    state = reduced.state;
    seq += 1;
  }
  throw new Error(`seed ${seed} 没有走到可召唤局面`);
}

describe('候选生成', () => {
  it('draft 候选：每张手牌一个 draft-pick（golden）', () => {
    const state = seasons.setup(2, { pool: 'standard' }, createRng('golden-draft'));
    const view = seasons.view(state, 0, true);
    expect(generateCandidates(view, 0)).toMatchSnapshot();
  });

  it('organize 候选：C(9,3) 且全部 3 张（golden）', () => {
    let state = seasons.setup(2, { pool: 'standard' }, createRng('golden-organize'));
    let seq = 0;
    while (state.phase === 'draft') {
      const actor = actorOf(state);
      if (actor === null) throw new Error('actorOf returned null');
      const view = seasons.view(state, actor, true);
      const action = generateCandidates(view, actor)[0];
      if (!action) throw new Error('no draft candidates');
      const reduced = seasons.reduce(state, actor, action, {
        now: 0,
        rng: createRng(`golden-organize:${seq + 1}`),
      });
      if (!reduced.ok) throw new Error(reduced.message);
      state = reduced.state;
      seq += 1;
    }
    expect(state.phase).toBe('organize');
    const actor = actorOf(state);
    if (actor === null) throw new Error('actorOf returned null');
    const candidates = generateCandidates(seasons.view(state, actor, true), actor);
    expect(candidates).toHaveLength(84);
    expect(candidates.every((action) => action.type === 'organize')).toBe(true);
    expect(candidates).toMatchSnapshot();
  });

  it('play 候选包含 summon/end-turn（golden）', () => {
    const { candidates } = reachSummonable('golden-play');
    expect(candidates.length).toBeGreaterThan(0);
    expect(candidates.length).toBeLessThanOrEqual(200);
    expect(candidates.some((action) => action.type === 'summon')).toBe(true);
    expect(candidates.some((action) => action.type === 'end-turn')).toBe(true);
    expect(candidates).toMatchSnapshot();
  });

  it('play 起始候选含 draft-dice（golden）', () => {
    const state = reachPlay('golden-dice');
    const actor = actorOf(state);
    if (actor === null) throw new Error('actorOf returned null');
    const candidates = generateCandidates(seasons.view(state, actor, true), actor);
    expect(candidates.some((action) => action.type === 'draft-dice')).toBe(true);
    expect(candidates).toMatchSnapshot();
  });

  it('只读 view：冻结后仍能生成候选', () => {
    const state = reachPlay('readonly-view');
    const actor = actorOf(state);
    if (actor === null) throw new Error('actorOf returned null');
    const view = deepFreeze(seasons.view(state, actor, true));
    expect(() => generateCandidates(view, actor)).not.toThrow();
  });
});
