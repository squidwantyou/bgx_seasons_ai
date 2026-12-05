import { describe, expect, it } from 'vitest';
import { seasons } from '@bgx/seasons/server/engine';
import { createRng } from '../src/rng.js';
import { generateCandidates } from '../src/policy/candidates.js';
import { RandomLegalPolicy } from '../src/policy/random.js';
import { runA2Game } from '../src/engine/a2.js';

const policy = new RandomLegalPolicy();

describe('a2 单局', () => {
  it('同 seed 同结果、同轨迹', () => {
    const first = runA2Game({ seed: 'a2-det-1', policy, keepTrace: true });
    const second = runA2Game({ seed: 'a2-det-1', policy, keepTrace: true });
    expect(second.steps).toBe(first.steps);
    expect(second.finalStateHash).toBe(first.finalStateHash);
    expect(second.traceHash).toBe(first.traceHash);
    expect(second.rankings).toEqual(first.rankings);
    expect(second.trace).toEqual(first.trace);
  });

  it('完整跑完并给出终局排名', () => {
    const result = runA2Game({ seed: 'a2-finish-1', policy });
    expect(result.steps).toBeGreaterThan(0);
    expect(result.rankings).toHaveLength(2);
    expect(result.scores).toHaveLength(2);
    expect(result.rankings.map((entry) => entry.seat).sort()).toEqual([0, 1]);
  });

  it('多个 seed 都能在 guard 内结束', () => {
    for (let i = 0; i < 20; i += 1) {
      const result = runA2Game({ seed: `a2-sweep-${i}`, policy, maxSteps: 20_000 });
      expect(result.finalStateHash).toMatch(/^[0-9a-f]{64}$/);
      expect(result.steps).toBeLessThan(20_000);
    }
  });

  it('候选生成稳定且有上限', () => {
    const state = seasons.setup(2, { pool: 'standard' }, createRng('a2-candidates-1'));
    const view = seasons.view(state, 0, true);
    const first = generateCandidates(view, 0);
    const second = generateCandidates(view, 0);
    expect(first.length).toBeGreaterThan(0);
    expect(first.length).toBeLessThanOrEqual(200);
    expect(second).toEqual(first);
    expect(first[0]?.type).toBe('draft-pick');
    expect(first.every((action) => action.type === 'draft-pick')).toBe(true);
  });
});
