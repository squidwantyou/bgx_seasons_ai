import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { createRng } from '../src/rng.js';
import {
  V3_STAGES,
  crossoverGenomeV3,
  loadStartGenome,
  mutateGenomeV3,
  runEvolutionV3,
  stageGeneCount,
  type V3StageSpec,
} from '../src/evo/evolve-v3.js';
import { defaultGenomeV3Params, makeGenomeV3 } from '../src/policy/schema3.js';

const temps: string[] = [];
function tempDir(): string {
  const dir = mkdtempSync(join(tmpdir(), 'evolve-v3-'));
  temps.push(dir);
  return dir;
}
afterEach(() => {
  for (const dir of temps.splice(0)) rmSync(dir, { recursive: true, force: true });
});

describe('genome v3 evolution', () => {
  it('stage gene counts match the design', () => {
    expect(V3_STAGES.map((stage) => stageGeneCount(stage))).toEqual([317, 297, 1140, 90, 1140]);
    expect(V3_STAGES.reduce((sum, stage) => sum + stageGeneCount(stage), 0)).toBe(2984);
  });

  it('mutates only active groups, preserves everything else', () => {
    const base = makeGenomeV3(defaultGenomeV3Params());
    const child = mutateGenomeV3(base, ['actions'], createRng('mutate-actions'), 3);
    expect(child.id).not.toBe(base.id);
    expect(child.params.base.weights).toEqual(base.params.base.weights);
    expect(child.params.cardTime).toEqual(base.params.cardTime);
    expect(child.params.macro).toEqual(base.params.macro);
    expect(child.params.base.actions).not.toEqual(base.params.base.actions);
  });

  it('crossover keeps inactive groups from the left parent', () => {
    const left = makeGenomeV3(defaultGenomeV3Params());
    const right = mutateGenomeV3(left, ['actions'], createRng('right'), 3);
    const child = crossoverGenomeV3(left, right, ['elements'], createRng('cross'));
    expect(child.params.base.actions).toEqual(left.params.base.actions);
    expect(child.params.cardTime).toEqual(left.params.cardTime);
  });

  it('runs two stages, writes checkpoint/stage/champion, and resumes safely', () => {
    const outDir = tempDir();
    const stages: V3StageSpec[] = [
      { id: 'A', label: 'test-base', groups: ['actions'], generations: 1 },
      { id: 'B', label: 'test-elements', groups: ['elements'], generations: 1 },
    ];
    const start = makeGenomeV3(defaultGenomeV3Params());
    const options = {
      outDir,
      startGenome: start,
      stages,
      population: 4,
      gamesPerGenome: 4,
      validationGames: 4,
      trainSeedBase: 1,
      validationSeedBase: 200_000,
      eliteCount: 2,
      tournamentSize: 2,
    } as const;
    const result = runEvolutionV3(options);
    expect(result.history).toHaveLength(2);
    expect(result.champion.id).toBe(result.history[1]?.acceptedId);
    expect(existsSync(join(outDir, 'checkpoint.json'))).toBe(true);
    expect(existsSync(join(outDir, 'stages', 'A.json'))).toBe(true);
    expect(existsSync(join(outDir, 'stages', 'B.json'))).toBe(true);
    expect(existsSync(join(outDir, 'champion.json'))).toBe(true);
    const stageA = JSON.parse(readFileSync(join(outDir, 'stages', 'A.json'), 'utf8')) as {
      candidate: { id: string };
      accepted: boolean;
    };
    expect(stageA.candidate.id).toHaveLength(16);
    expect(typeof stageA.accepted).toBe('boolean');

    const resumed = runEvolutionV3({ ...options, resume: true });
    expect(resumed.history).toHaveLength(2);
    expect(resumed.champion.id).toBe(result.champion.id);
  });

  it('refuses to overwrite a checkpoint without resume', () => {
    const outDir = tempDir();
    const options = {
      outDir,
      startGenome: makeGenomeV3(defaultGenomeV3Params()),
      stages: [{ id: 'A', label: 'test', groups: ['actions'], generations: 1 }] satisfies V3StageSpec[],
      population: 2,
      gamesPerGenome: 2,
      validationGames: 2,
      trainSeedBase: 1,
      validationSeedBase: 200_000,
    };
    runEvolutionV3(options);
    expect(() => runEvolutionV3(options)).toThrow(/checkpoint/);
  });

  it('loadStartGenome falls back to defaults', () => {
    const genome = loadStartGenome(join(tempDir(), 'missing.json'));
    expect(genome.params.schema).toBe(3);
    expect(genome.id).toBe(makeGenomeV3(defaultGenomeV3Params()).id);
  });
});
