import { describe, expect, it } from 'vitest';
import {
  WarmStartAccumulator,
  assertTrainingSeedRange,
  buildWarmStartGenome,
  runWarmStart,
  shrink,
} from '../src/policy/warmstart.js';
import { defaultGenomeV3Params, makeGenomeV3 } from '../src/policy/schema3.js';

describe('warm start accumulator', () => {
  it('dedupes per game and computes card/season means', () => {
    const accumulator = new WarmStartAccumulator();
    accumulator.addGame(
      [
        { cardId: 1, season: 0 },
        { cardId: 1, season: 0 },
        { cardId: 2, season: 1 },
      ],
      10,
    );
    accumulator.addGame([{ cardId: 1, season: 0 }], -2);
    const stats = accumulator.stats();

    expect(stats.totalObservations).toBe(3);
    expect(stats.baseline).toBe(6);
    expect(stats.cardSeason.get('1:0')).toEqual({ count: 2, sum: 8 });
    expect(stats.cardSeason.get('2:1')).toEqual({ count: 1, sum: 10 });
    expect(stats.card.get(1)).toEqual({ count: 2, sum: 8 });
    expect(stats.season.get(0)).toEqual({ count: 2, sum: 8 });
  });

  it('applies shrink and writes cardTime/timeBias', () => {
    const accumulator = new WarmStartAccumulator();
    accumulator.addGame(
      [
        { cardId: 1, season: 0 },
        { cardId: 2, season: 1 },
      ],
      10,
    );
    accumulator.addGame([{ cardId: 1, season: 0 }], -2);
    const genome = buildWarmStartGenome(accumulator.stats());

    // card 1 / season 0: x = 4 - 4 - 4 + 6 = 2; shrink(2,2,50)=2/26; *0.5
    expect(genome.params.cardTime[1]?.[0]).toBeCloseTo(0.0385, 4);
    // card 2 / season 1: x = 10 - 10 - 10 + 6 = -4
    expect(genome.params.cardTime[2]?.[1]).toBeCloseTo(-0.0392, 4);
    expect(genome.params.timeBias[0]).toBeCloseTo(-0.0099, 4);
    expect(genome.params.timeBias[1]).toBeCloseTo(0.01, 4);
    expect(genome.params.macro).toEqual(expect.any(Object));
    expect(genome.id).not.toBe(makeGenomeV3(defaultGenomeV3Params()).id);
  });

  it('shrink is zero without observations', () => {
    expect(shrink(1.5, 0, 50)).toBe(0);
    expect(shrink(1.5, 50, 50)).toBe(0.75);
  });
});

describe('warm start seed guard', () => {
  it('accepts the training range', () => {
    expect(() => assertTrainingSeedRange(1, 2)).not.toThrow();
    expect(() => assertTrainingSeedRange(99_999, 4)).not.toThrow();
    expect(() => assertTrainingSeedRange(100_000, 2)).not.toThrow();
  });

  it('rejects odd games and seeds beyond 100000', () => {
    expect(() => assertTrainingSeedRange(1, 3)).toThrow(/偶数/);
    expect(() => assertTrainingSeedRange(100_000, 4)).toThrow(/训练 seed/);
    expect(() => assertTrainingSeedRange(200_000, 2)).toThrow(/训练 seed/);
  });
});

describe('warm start run', () => {
  it('runs a tiny self-play batch without touching validation seeds', () => {
    const result = runWarmStart({ games: 4, seedBase: 1, opponentMode: 'random', maxSteps: 2000 });
    expect(result.report.games).toBe(4);
    expect(result.report.totalObservations).toBeGreaterThan(0);
    expect(result.genome.params.cardTime[1]).toHaveLength(12);
    expect(result.report.seasonCounts).toHaveLength(12);
  });
});
