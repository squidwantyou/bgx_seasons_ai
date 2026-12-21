import { describe, expect, it } from 'vitest';

import { RandomLegalPolicy } from '../src/policy/random.js';
import { GreedyPolicy } from '../src/policy/greedy.js';
import type { SeasonsPolicy } from '../src/policy/types.js';
import { evaluateStrength, wilsonInterval } from '../src/training/strength-eval.js';

describe('strength-eval 棋力评估', () => {
  it('Wilson 区间与手算一致并夹在 [0,1]', () => {
    const interval = wilsonInterval(0.5, 100);
    expect(interval.low).toBeGreaterThan(0.4);
    expect(interval.low).toBeLessThan(0.5);
    expect(interval.high).toBeGreaterThan(0.5);
    expect(interval.high).toBeLessThan(0.6);
    expect(wilsonInterval(1, 10).low).toBeGreaterThan(0.65);
    expect(wilsonInterval(1, 10).high).toBeCloseTo(1, 12);
    expect(wilsonInterval(0, 10).low).toBe(0);
    expect(wilsonInterval(Number.NaN, 10)).toEqual({ low: 0, high: 1 });
  });

  it('A2 对局：奇偶换座、统计守恒、耗时有限', () => {
    const candidate = new GreedyPolicy();
    const opponent = new RandomLegalPolicy();
    const seats: number[] = [];
    const spy: SeasonsPolicy = {
      id: 'seat-spy',
      decide(view, candidates, ctx) {
        seats.push(ctx.seat);
        return candidate.decide(view, candidates, ctx);
      },
    };
    const summary = evaluateStrength(spy, opponent, {
      games: 3,
      seed: 'strength-eval-seat',
      maxSteps: 1200,
      onGame: () => {},
    });
    // 候选方 3 局奇偶换座：seat 0/1 都出现过。
    expect([...new Set(seats)].sort()).toEqual([0, 1]);
    expect(summary.games).toBe(3);
    expect(summary.wins + summary.losses + summary.draws + summary.failures).toBe(3);
    expect(summary.winRate).toBeGreaterThanOrEqual(0);
    expect(summary.winRate).toBeLessThanOrEqual(100);
    expect(summary.wilson95.low).toBeLessThanOrEqual(summary.winRate);
    expect(summary.wilson95.high).toBeGreaterThanOrEqual(summary.winRate);
    expect(summary.decisions).toBeGreaterThan(0);
    expect(summary.decisionMs.max).toBeGreaterThanOrEqual(0);
    expect(summary.candidate).toBe('seat-spy');
    expect(summary.opponent).toBe('random-legal-v1');
  });

  it('draftInfo 选项只在开启时注入候选策略的 ctx', () => {
    const seen: boolean[] = [];
    const candidate: SeasonsPolicy = {
      id: 'draftinfo-probe',
      decide(_view, candidates, ctx) {
        seen.push(ctx.draftInfo !== undefined);
        return { action: candidates[0]!, candidateIndex: 0, score: 0 };
      },
    };
    const summary = evaluateStrength(candidate, new RandomLegalPolicy(), {
      games: 1,
      seed: 'strength-eval-draft-info',
      draftInfo: true,
      maxSteps: 400,
    });
    expect(summary.failures).toBe(0);
    expect(seen.length).toBeGreaterThan(0);
    // 首次决策来自 setup/initial pick，DraftKnowledgeBook 也会给一个（空的）info。
    expect(seen.some((value) => value)).toBe(true);
  });

  it('非法局数时报错', () => {
    expect(() =>
      evaluateStrength(new RandomLegalPolicy(), new RandomLegalPolicy(), {
        games: 0,
        seed: 'bad',
      }),
    ).toThrow(/正整数/);
  });
});
