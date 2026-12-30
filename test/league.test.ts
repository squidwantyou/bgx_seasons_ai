import { existsSync, mkdtempSync, writeFileSync, rmSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { evaluateLeagueBatch } from '../src/evo/league-batch.js';
import { runLeagueEvolution } from '../src/evo/evolve-league.js';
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
