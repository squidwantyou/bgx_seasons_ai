import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  canonicalParams,
  crossoverParams,
  genomeId,
  makeGenome,
  mutateParams,
  randomGenome,
} from '../src/evo/genome.js';
import { loadEngineInfo, runEvolution, type EvolutionOptions } from '../src/evo/evolve.js';
import { evaluateGenome } from '../src/evo/evaluate.js';
import { defaultParams, parseParams } from '../src/policy/params.js';
import { createRng } from '../src/rng.js';

const ENGINE = { package: '@bgx/seasons', version: 'test', commit: null, engineSha256: 'test' };

function options(dir: string, overrides: Partial<EvolutionOptions> = {}): EvolutionOptions {
  return {
    seed: 'evo-test',
    generations: 2,
    populationSize: 3,
    gamesPerGenome: 4,
    validationGames: 4,
    trainSeedBase: 1,
    validationSeedBase: 200_000,
    checkpointPath: join(dir, 'checkpoint.json'),
    metricsPath: join(dir, 'metrics.jsonl'),
    summaryPath: join(dir, 'summary.json'),
    championPath: join(dir, 'champion.json'),
    hallOfFamePath: join(dir, 'hall-of-fame.json'),
    resume: false,
    eliteCount: 1,
    tournamentSize: 2,
    mutationSigma: 0.2,
    engine: ENGINE,
    ...overrides,
  };
}

describe('genome', () => {
  it('同参数同 id，变异后仍是合法参数', () => {
    const params = defaultParams();
    expect(genomeId(params)).toBe(genomeId(parseParams(params)));
    const mutated = mutateParams(params, createRng('mutate'), 0.3);
    expect(parseParams(mutated)).toEqual(mutated);
    expect(genomeId(mutated)).not.toBe(genomeId(params));
    const child = crossoverParams(params, mutated, createRng('cross'));
    expect(() => parseParams(child)).not.toThrow();
    expect(() => randomGenome(createRng('random'))).not.toThrow();
  });

  it('同 genome/seed 的评估可复现', () => {
    const genome = makeGenome(defaultParams());
    const first = evaluateGenome(genome, { games: 4, seedBase: 300_000 });
    const second = evaluateGenome(genome, { games: 4, seedBase: 300_000 });
    expect(second).toEqual(first);
  });

  it('同 seed 同变异结果', () => {
    const left = mutateParams(defaultParams(), createRng('same'), 0.2);
    const right = mutateParams(defaultParams(), createRng('same'), 0.2);
    expect(canonicalParams(left)).toBe(canonicalParams(right));
  });
});

describe('evolution', () => {
  it('跑完两代并写 checkpoint / champion / metrics', () => {
    const dir = mkdtempSync(join(tmpdir(), 'evo-test-'));
    const result = runEvolution(options(dir));
    expect(result.history).toHaveLength(2);
    const checkpoint = JSON.parse(readFileSync(join(dir, 'checkpoint.json'), 'utf8')) as { generation: number };
    expect(checkpoint.generation).toBe(2);
    const champion = JSON.parse(readFileSync(join(dir, 'champion.json'), 'utf8')) as {
      schema: number;
      params: unknown;
      engine: { engineSha256: string };
    };
    expect(champion.schema).toBe(1);
    expect(champion.engine.engineSha256).toBe('test');
    expect(() => parseParams({ schema: 1, game: 'seasons', players: 2, policy: 'heuristic-v1', ...(champion.params as object) })).not.toThrow();
    const metrics = readFileSync(join(dir, 'metrics.jsonl'), 'utf8').trim().split('\n');
    expect(metrics.length).toBeGreaterThan(0);
    expect(metrics.some((line) => (JSON.parse(line) as { type: string }).type === 'generation')).toBe(true);
  });

  it('resume 从 checkpoint 继续到指定代数', () => {
    const dir = mkdtempSync(join(tmpdir(), 'evo-resume-'));
    runEvolution(options(dir, { generations: 2 }));
    const resumed = runEvolution(options(dir, { generations: 3, resume: true }));
    expect(resumed.history).toHaveLength(3);
    expect(resumed.history[2]?.generation).toBe(3);
  });

  it('训练 seed 与验证 seed 重叠时拒绝启动', () => {
    const dir = mkdtempSync(join(tmpdir(), 'evo-leak-'));
    expect(() =>
      runEvolution(options(dir, { trainSeedBase: 200_000, validationSeedBase: 200_000 })),
    ).toThrow(/重叠/);
  });

  it('engine.lock 能读出引擎信息', () => {
    const info = loadEngineInfo(join(process.cwd(), 'engine.lock.json'));
    expect(info.package).toBe('@bgx/seasons');
    expect(info.engineSha256).toMatch(/^[0-9a-f]{64}$/);
  });
});
