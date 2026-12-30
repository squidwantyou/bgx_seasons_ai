import { existsSync, mkdtempSync, writeFileSync, rmSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { evaluateLeagueBatch } from '../src/evo/league-batch.js';
import {
  ALL_GROUPS,
  leagueFitnessOf,
  runLeagueEvolution,
  wilsonLowerBound,
  type LeagueFitnessMode,
} from '../src/evo/evolve-league.js';
import { createRng } from '../src/rng.js';
import { mutateGenomeV3 } from '../src/evo/evolve-v3.js';
import { defaultGenomeV3Params, makeGenomeV3 } from '../src/policy/schema3.js';

const temps: string[] = [];
function tempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'league-'));
  temps.push(dir);
  return dir;
}
afterEach(() => {
  for (const dir of temps.splice(0)) rmSync(dir, { recursive: true, force: true });
});

describe('genome v3 league', () => {
  it('mirror evaluation is reproducible and splits seats', () => {
    const genome = makeGenomeV3(defaultGenomeV3Params());
    const job = {
      genomes: [genome],
      opponents: [{ name: 'self', params: genome.params }],
      games: 4,
      seedBase: 7,
      maxSteps: 2000,
    } as const;
    const first = evaluateLeagueBatch(job)[genome.id];
    const second = evaluateLeagueBatch(job)[genome.id];
    expect(first).toBeDefined();
    expect(first).toEqual(second);
    expect(first?.games).toBe(4);
    expect(first?.failures).toBe(0);
    expect(first?.wins).toBe(2);
    expect(first?.losses).toBe(2);
    expect(first?.winRate).toBe(0.5);
  });

  it('validates against every series opponent and reports per-opponent checks', async () => {
    const outDir = tempDir();
    const start = makeGenomeV3(defaultGenomeV3Params());
    const first = start;
    const second = mutateGenomeV3(start, ALL_GROUPS, createRng('league-series-test'), 3);
    const firstPath = join(outDir, 'first.json');
    const secondPath = join(outDir, 'second.json');
    writeFileSync(firstPath, JSON.stringify(first.params), { encoding: 'utf8' });
    writeFileSync(secondPath, JSON.stringify(second.params), { encoding: 'utf8' });
    const result = await runLeagueEvolution({
      outDir,
      startGenome: start,
      opponents: [firstPath],
      seriesOpponents: [firstPath, secondPath],
      population: 2,
      gamesPerGenome: 2,
      generations: 1,
      validationGames: 8,
      trainSeedBase: 1,
      validationSeedBase: 200_000,
      eliteCount: 1,
      tournamentSize: 2,
      workers: 1,
    });
    expect(result.record.seriesChecks).toHaveLength(2);
    expect(result.record.seriesChecks.map((check) => check.opponentId).sort()).toEqual(
      [first.id, second.id].sort(),
    );
    for (const check of result.record.seriesChecks) {
      expect(check.games).toBe(4);
      expect(check.wilsonLowerBound).toBeLessThanOrEqual(check.winRate);
    }
    // 默认 genome 对自身只有 50%，达不到缺省 0.55 门槛。
    expect(result.accepted).toBe(false);
  });

  it('series-min fitness takes the weakest opponent leg', () => {
    const params = defaultGenomeV3Params();
    const reg = { lambdaTime: 0, lambdaSmooth: 0, lambdaMacro: 0, lambdaPair: 0 };
    const score = {
      games: 300,
      wins: 180,
      losses: 120,
      draws: 0,
      failures: 0,
      winRate: 0.6,
      avgMargin: 0,
      fitness: 0.6,
      byOpponent: {
        a: { games: 100, wins: 70, losses: 30, draws: 0, failures: 0, winRate: 0.7 },
        b: { games: 100, wins: 60, losses: 40, draws: 0, failures: 0, winRate: 0.6 },
        c: { games: 100, wins: 50, losses: 50, draws: 0, failures: 0, winRate: 0.5 },
      },
    };
    const mode = (name: LeagueFitnessMode) => leagueFitnessOf(score, params, reg, name);
    expect(mode('series-min')).toBeCloseTo(0.5, 6);
    expect(mode('average')).toBeCloseTo(0.6, 6);
  });

  it('accumulates evaluation evidence across generations and records fitness mode', async () => {
    const outDir = tempDir();
    const start = makeGenomeV3(defaultGenomeV3Params());
    const opponentPath = join(outDir, 'opponent.json');
    writeFileSync(opponentPath, JSON.stringify(start.params), { encoding: 'utf8' });
    const result = await runLeagueEvolution({
      outDir,
      startGenome: start,
      opponents: [opponentPath],
      seriesOpponents: [opponentPath],
      population: 2,
      gamesPerGenome: 2,
      generations: 2,
      validationGames: 4,
      trainSeedBase: 11,
      validationSeedBase: 200_000,
      eliteCount: 1,
      tournamentSize: 2,
      workers: 1,
      fitnessMode: 'series-min',
    });
    const checkpoint = JSON.parse(readFileSync(join(outDir, 'checkpoint.json'), 'utf8')) as {
      evalHistory: Record<string, { games: number }>;
      config: { fitnessMode: string };
    };
    expect(checkpoint.config.fitnessMode).toBe('series-min');
    const games = Object.values(checkpoint.evalHistory).map((entry) => entry.games);
    expect(Math.max(...games)).toBe(4);
    expect(result.record.seriesChecks).toHaveLength(1);
  });

  it('wilson lower bound separates chance from a real edge', () => {
    expect(wilsonLowerBound(500, 1000)).toBeLessThan(0.5);
    expect(wilsonLowerBound(600, 1000)).toBeGreaterThan(0.5);
    expect(wilsonLowerBound(0, 0)).toBe(0);
  });

  it('runs a tiny league round and resumes from the checkpoint', async () => {
    const outDir = tempDir();
    const start = makeGenomeV3(defaultGenomeV3Params());
    const opponentPath = join(outDir, 'opponent.json');
    writeFileSync(opponentPath, JSON.stringify(start.params), { encoding: 'utf8' });
    const options = {
      outDir,
      startGenome: start,
      opponents: [opponentPath],
      population: 4,
      gamesPerGenome: 4,
      generations: 1,
      validationGames: 4,
      trainSeedBase: 1,
      validationSeedBase: 200_000,
      eliteCount: 2,
      tournamentSize: 2,
      workers: 1,
    } as const;
    const result = await runLeagueEvolution(options);
    expect(result.record.candidateValidation.games).toBe(4);
    expect(result.record.candidateValidation.failures).toBe(0);
    expect(existsSync(join(outDir, 'checkpoint.json'))).toBe(true);
    expect(existsSync(join(outDir, 'champion.json'))).toBe(true);
    expect(existsSync(join(outDir, 'summary.json'))).toBe(true);
    const checkpoint = JSON.parse(readFileSync(join(outDir, 'checkpoint.json'), 'utf8')) as {
      generation: number;
      population: unknown[];
    };
    expect(checkpoint.generation).toBe(1);
    expect(checkpoint.population).toHaveLength(4);

    const resumed = await runLeagueEvolution({ ...options, resume: true });
    expect(resumed.record.candidateValidation).toEqual(result.record.candidateValidation);
    expect(resumed.champion.id).toBe(result.champion.id);
  });
});
