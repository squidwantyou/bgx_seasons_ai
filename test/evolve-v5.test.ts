import { describe, expect, it } from 'vitest';
import { evaluateGenomeV5 } from '../src/evo/evaluate.js';
import {
  ALL_V5_GROUPS,
  crossoverGenomeV5,
  initialPopulationV5,
  mutateGenomeV5,
  mutateOneGeneV5,
  playGamesV5,
  scoreFromGames,
  scoreOnBank,
  selectHardSeeds,
  selectRepresentativeSeeds,
  type V5GameResult,
} from '../src/evo/evolve-v5.js';
import { createRng } from '../src/rng.js';
import { runA2Game } from '../src/engine/a2.js';
import { HeuristicPolicyV5 } from '../src/policy/heuristic-v5.js';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import {
  canonicalGenomeV5Object,
  defaultGenomeV5Params,
  makeGenomeV5,
  type GenomeV5,
} from '../src/policy/schema5.js';
import { defaultGenomeV3Params } from '../src/policy/schema3.js';

function game(overrides: Partial<V5GameResult>): V5GameResult {
  return {
    seed: 's',
    opponent: 'o',
    focusSeat: 0,
    won: false,
    draw: false,
    margin: 0,
    failed: false,
    ...overrides,
  };
}

function leafDiffCount(left: unknown, right: unknown): number {
  if (typeof left !== 'object' || left === null || typeof right !== 'object' || right === null) {
    return Object.is(left, right) ? 0 : 1;
  }
  if (Array.isArray(left) !== Array.isArray(right)) return 1;
  const leftRecord = left as Record<string, unknown>;
  const rightRecord = right as Record<string, unknown>;
  const keys = new Set([...Object.keys(leftRecord), ...Object.keys(rightRecord)]);
  let count = 0;
  for (const key of keys) count += leafDiffCount(leftRecord[key], rightRecord[key]);
  return count;
}

describe('genome v5 GA operators', () => {
  it('每次 mutation 只改变一个基因', () => {
    const base = makeGenomeV5(defaultGenomeV5Params());
    const rng = createRng('v5-one-gene');
    for (let index = 0; index < 40; index += 1) {
      const child = mutateOneGeneV5(base, ALL_V5_GROUPS, rng, 1);
      expect(child.id).not.toBe(base.id);
      expect(
        leafDiffCount(
          canonicalGenomeV5Object(base.params),
          canonicalGenomeV5Object(child.params),
        ),
      ).toBe(1);
    }
  });

  it('整数阈值按 ±1 步长变异，不再被四舍五入卡住', () => {
    const base = makeGenomeV5(defaultGenomeV5Params());
    const rng = createRng('v5-integer-threshold');
    const defaults = base.params.base.thresholds;
    const months = new Set<number>([defaults.saveEnergyMonth]);
    for (let index = 0; index < 80; index += 1) {
      const child = mutateGenomeV5(base, ALL_V5_GROUPS, rng, 1);
      const thresholds = child.params.base.thresholds;
      expect(thresholds.saveEnergyMonth).toBeGreaterThanOrEqual(18);
      expect(thresholds.saveEnergyMonth).toBeLessThanOrEqual(36);
      expect(thresholds.saveEnergyReserve).toBeGreaterThanOrEqual(0);
      expect(thresholds.saveEnergyReserve).toBeLessThanOrEqual(12);
      expect(Math.abs(thresholds.saveEnergyMonth - defaults.saveEnergyMonth)).toBeLessThanOrEqual(1);
      expect(Math.abs(thresholds.saveEnergyReserve - defaults.saveEnergyReserve)).toBeLessThanOrEqual(1);
      months.add(thresholds.saveEnergyMonth);
    }
    expect(months.size).toBeGreaterThan(1);
  });

  it('冻结的 group 不产生变化；只放开 dice 时只有 dice 会变', () => {
    const base = makeGenomeV5(defaultGenomeV5Params());
    const frozen = mutateGenomeV5(base, [], createRng('v5-frozen'), 1);
    expect(frozen.id).toBe(base.id);

    const diceOnly = mutateGenomeV5(base, ['dice'], createRng('v5-dice-only'), 1);
    const left = canonicalGenomeV5Object(base.params) as Record<string, any>;
    const right = canonicalGenomeV5Object(diceOnly.params) as Record<string, any>;
    delete left.base.dice;
    delete right.base.dice;
    expect(right).toEqual(left);
  });

  it('双起点初始种群包含两个 seed，且去重', () => {
    const left = makeGenomeV5(defaultGenomeV5Params());
    const right = mutateGenomeV5(left, ALL_V5_GROUPS, createRng('v5-alt-start'), 2);
    expect(right.id).not.toBe(left.id);
    const population = initialPopulationV5([left, right], 8, ALL_V5_GROUPS, createRng('v5-init'), 1);
    expect(population).toHaveLength(8);
    expect(new Set(population.map((genome) => genome.id)).size).toBe(8);
    expect(population.some((genome) => genome.id === left.id)).toBe(true);
    expect(population.some((genome) => genome.id === right.id)).toBe(true);
  });

  it('crossover 后代是合法 v5 genome', () => {
    const left = makeGenomeV5(defaultGenomeV5Params());
    const right = mutateGenomeV5(left, ALL_V5_GROUPS, createRng('v5-right'), 2);
    const child = crossoverGenomeV5(left, right, ALL_V5_GROUPS, createRng('v5-crossover'));
    expect(child.params.schema).toBe(5);
    expect(child.id).not.toBe(left.id);
  });

  it('代表对局优先取 champion 的真正败局，组间分散，再考虑和局/胜局', () => {
    const results: V5GameResult[] = [
      game({ seed: 'a', opponent: 'r5', focusSeat: 0, margin: -2 }),
      game({ seed: 'b', opponent: 'r5', focusSeat: 1, margin: -5 }),
      game({ seed: 'c', opponent: 'r6', focusSeat: 0, margin: -1 }),
      game({ seed: 'd', opponent: 'r6', focusSeat: 1, draw: true, margin: 0 }),
      game({ seed: 'e', opponent: 'r6', focusSeat: 0, won: true, margin: 3 }),
    ];
    const two = selectHardSeeds(results, 2);
    expect(two).toHaveLength(2);
    expect(two.every((entry) => entry.kind === 'loss')).toBe(true);
    expect(two.map((entry) => entry.seed).sort()).toEqual(['a', 'c']);

    const three = selectHardSeeds(results, 3);
    expect(three).toHaveLength(3);
    expect(three.every((entry) => entry.kind === 'loss')).toBe(true);

    const four = selectHardSeeds(results, 4);
    expect(four).toHaveLength(4);
    expect(four[3]?.kind).toBe('draw');

    const five = selectHardSeeds(results, 5);
    expect(five[4]?.kind).toBe('win');
  });

  it('代表对局会标出当轮已赢过该败局的另一个 genome', () => {
    const champion: V5GameResult[] = [
      game({ seed: 's1', opponent: 'r5', focusSeat: 0, margin: -2 }),
      game({ seed: 's2', opponent: 'r6', focusSeat: 1, margin: -4 }),
      game({ seed: 's3', opponent: 'r6', focusSeat: 0, margin: -1 }),
    ];
    const second: V5GameResult[] = [
      game({ seed: 's2', opponent: 'r6', focusSeat: 1, won: true, margin: 5 }),
      game({ seed: 's3', opponent: 'r6', focusSeat: 0, won: true, margin: 7 }),
    ];
    const third: V5GameResult[] = [
      game({ seed: 's1', opponent: 'r5', focusSeat: 0, won: true, margin: 4 }),
    ];
    const selected = selectRepresentativeSeeds(
      champion,
      [
        { id: 'second', rank: 1, results: second },
        { id: 'third', rank: 2, results: third },
      ],
      3,
    );
    expect(selected.map((entry) => entry.seed)).toEqual(['s3', 's2', 's1']);
    expect(selected.map((entry) => entry.winnableBy)).toEqual(['second', 'second', 'third']);
    expect(selected.every((entry) => entry.kind === 'loss')).toBe(true);
  });

  it('胜/负/和/失败的游戏结果聚合成 GenomeScore', () => {
    const score = scoreFromGames([
      game({ opponent: 'r5', focusSeat: 0, won: true, margin: 10 }),
      game({ opponent: 'r5', focusSeat: 1, margin: -5 }),
      game({ opponent: 'r6', focusSeat: 0, draw: true, margin: 0 }),
      game({ opponent: 'r6', focusSeat: 1, failed: true, margin: -200 }),
    ]);
    expect(score.games).toBe(4);
    expect(score.wins).toBe(1);
    expect(score.losses).toBe(2);
    expect(score.draws).toBe(1);
    expect(score.failures).toBe(1);
    expect(score.avgMargin).toBeCloseTo(-48.75, 12);
    expect(score.winRate).toBe(0.25);
    expect(score.byOpponent['r5']).toMatchObject({ games: 2, wins: 1, losses: 1, draws: 0 });
    expect(score.byOpponent['r6']).toMatchObject({ games: 2, wins: 0, losses: 1, draws: 1, failures: 1 });
  });

  it('聚合结果与 evaluateGenomeV5 对同一批对局完全一致', () => {
    const genome: GenomeV5 = makeGenomeV5(defaultGenomeV5Params());
    const opponent = {
      name: 'v3-default',
      policy: new HeuristicPolicyV3(defaultGenomeV3Params()),
    };
    const games = 8;
    const seedBase = 123456;
    const expected = evaluateGenomeV5(genome, {
      games,
      seedBase,
      maxSteps: 1000,
      opponents: [opponent],
      computeHashes: false,
    });
    const actual = scoreFromGames(playGamesV5(genome, [opponent], games, seedBase, 1000));
    expect(actual).toEqual(expected);
  });

  it('scoreOnBank 用代表对局的自己终局得分之和，不是胜负或分差', () => {
    const genome = makeGenomeV5(defaultGenomeV5Params());
    const opponent = {
      name: 'v3-default',
      policy: new HeuristicPolicyV3(defaultGenomeV3Params()),
    };
    const seed = 'unit-score-bank';
    const result = runA2Game({
      seed,
      policy: new HeuristicPolicyV5(genome.params),
      opponent: opponent.policy,
      focusSeat: 0,
      maxSteps: 1000,
      computeHashes: false,
    });
    const score = scoreOnBank(
      genome,
      [{ seed, opponent: opponent.name, focusSeat: 0, margin: 0, kind: 'loss' }],
      new Map([[opponent.name, opponent]]),
      1000,
    );
    expect(score.total).toBe(1);
    expect(score.score).toBe(result.scores[0]);
    expect(score.wins).toBe(result.winner === 0 ? 1 : 0);
    expect(score.failures).toBe(0);
    expect(scoreOnBank(genome, [], new Map(), 1000)).toEqual({ score: 0, wins: 0, total: 0, failures: 0 });
  });
});
