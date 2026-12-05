import { describe, expect, it } from 'vitest';
import { seasons } from '@bgx/seasons/server/engine';
import type { SeasonsState } from '@bgx/seasons/server/engine';
import type { SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { actorOf } from '../src/engine/actor.js';
import { generateCandidates } from '../src/policy/candidates.js';
import { HeuristicPolicy } from '../src/policy/heuristic.js';
import { defaultParams } from '../src/policy/params.js';
import { createRng } from '../src/rng.js';

function reachPlay(seed: string): SeasonsState {
  let state = seasons.setup(2, { pool: 'standard' }, createRng(seed));
  for (let step = 0; step < 400; step += 1) {
    if (state.phase === 'play') return state;
    const actor = actorOf(state);
    if (actor === null) break;
    const view = seasons.view(state, actor, true);
    const candidates = generateCandidates(view, actor);
    const action = candidates[0];
    if (!action) throw new Error('没有候选');
    const result = seasons.reduce(state, actor, action, {
      now: 0,
      rng: createRng(`${seed}:${step + 1}`),
    });
    if (!result.ok) throw new Error(`${result.code}: ${result.message}`);
    state = result.state;
  }
  throw new Error('未到达 play 阶段');
}

function playView(state: SeasonsState): { view: SeasonsGameView; seat: number } {
  const seat = actorOf(state);
  if (seat === null) throw new Error('没有行动者');
  return { view: seasons.view(state, seat, true), seat };
}

describe('HeuristicPolicy', () => {
  it('在 play 阶段返回候选中的动作，且分数有限', () => {
    const state = reachPlay('heuristic:0');
    const { view, seat } = playView(state);
    const candidates = generateCandidates(view, seat);
    const policy = new HeuristicPolicy();
    const decision = policy.decide(view, candidates, {
      seat,
      rng: createRng('heuristic:0:decide'),
      params: defaultParams(),
      policyId: policy.id,
    });
    expect(decision.candidateIndex).toBeGreaterThanOrEqual(0);
    expect(decision.candidateIndex).toBeLessThan(candidates.length);
    expect(decision.action).toEqual(candidates[decision.candidateIndex]);
    expect(Number.isFinite(decision.score)).toBe(true);
  });

  it('同 seed 同 view 的选择确定', () => {
    const state = reachPlay('heuristic:1');
    const { view, seat } = playView(state);
    const candidates = generateCandidates(view, seat);
    const policy = new HeuristicPolicy();
    const context = {
      seat,
      rng: createRng('heuristic:1:decide'),
      params: defaultParams(),
      policyId: policy.id,
    };
    const first = policy.decide(view, candidates, context);
    const second = policy.decide(view, candidates, {
      ...context,
      rng: createRng('heuristic:1:decide'),
    });
    expect(second.candidateIndex).toBe(first.candidateIndex);
    expect(second.action).toEqual(first.action);
  });
});
