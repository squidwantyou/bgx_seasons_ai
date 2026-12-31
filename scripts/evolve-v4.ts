/**
 * Planner genome (v4) evolution.
 *
 * The new v4 structure = `prior` (a nested v3 action/value genome) + `planner`
 * search budget genes. This loop evolves the planner genes of a warm-start
 * genome (default: v4 wrapper around the r5 v3 champion) against a fixed v3
 * opponent, using real full-game rollout search for fitness.
 *
 * Each genome is evaluated by a separate child process (`evaluate-v4.ts`) on
 * the same pair seed range, so all genomes in a generation see the same games
 * (paired comparison) and the parent stays light.
 */
import { spawn } from 'node:child_process';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createRng } from '../src/rng.js';
import { loadStartGenome } from '../src/evo/evolve-v3.js';
import { genomeV4FromV3, makeGenomeV4, normalizeGenomeV4, type GenomeV4, type PlannerParams } from '../src/policy/schema4.js';

function arg(name: string, fallback?: string): string {
  const index = process.argv.indexOf(`--${name}`);
  if (index >= 0 && index + 1 < process.argv.length) return process.argv[index + 1]!;
  if (fallback !== undefined) return fallback;
  throw new Error(`missing --${name}`);
}

const startPath = arg('start', 'data/evolve-league-r5-champion.json');
const outDir = resolve(arg('out', 'data/evolve-v4'));
const populationSize = Number(arg('population', '6'));
const generations = Number(arg('generations', '2'));
const pairs = Number(arg('pairs', '8'));
const seedBase = Number(arg('seed-base', '610000'));
const workers = Number(arg('workers', '3'));
const opponentSpecs = process.argv.flatMap((value, index) =>
  value === '--opponent' && process.argv[index + 1] ? [process.argv[index + 1]!] : [],
);
const opponentArgs = opponentSpecs.length > 0 ? opponentSpecs : ['v3=data/evolve-league-r5-champion.json'];
const opponentName = opponentArgs[0]!.split('=', 2)[0]!;

const CANDIDATE_LIMITS = [0, 1, 2, 3, 4, 6] as const;
const MARGINS = [0.5, 1, 1.5, 2, 3, 5, 10, 1000] as const;
const PLAYOUTS = [1, 2] as const;
const MIN_MONTHS = [0, 4, 8, 12, 16, 20] as const;
const MAX_MONTHS = [11, 23, 35] as const;

const rng = createRng(`${seedBase}:evolve-v4`);

function randomValue<T>(items: readonly T[]): T {
  return items[rng.int(items.length)]!;
}

function mutatePlanner(planner: PlannerParams, strength = 1): PlannerParams {
  let candidateLimit = planner.candidateLimit;
  let marginThreshold = planner.marginThreshold;
  let playouts = planner.playouts;
  let minMonth = planner.minMonth;
  let maxMonth = planner.maxMonth;
  if (rng.next() < 0.45 * strength) candidateLimit = randomValue(CANDIDATE_LIMITS);
  if (rng.next() < 0.45 * strength) marginThreshold = randomValue(MARGINS);
  if (rng.next() < 0.25 * strength) playouts = randomValue(PLAYOUTS);
  if (rng.next() < 0.4 * strength) minMonth = randomValue(MIN_MONTHS);
  if (rng.next() < 0.4 * strength) maxMonth = randomValue(MAX_MONTHS);
  if (minMonth > maxMonth) {
    // keep the window valid; put the whole mutated window on one side
    if (rng.next() < 0.5) minMonth = 0;
    else maxMonth = 35;
  }
  return { candidateLimit, marginThreshold, playouts, minMonth, maxMonth };
}

function crossoverPlanner(left: PlannerParams, right: PlannerParams): PlannerParams {
  const pick = <T>(a: T, b: T): T => (rng.next() < 0.5 ? a : b);
  let minMonth = pick(left.minMonth, right.minMonth);
  let maxMonth = pick(left.maxMonth, right.maxMonth);
  if (minMonth > maxMonth) {
    minMonth = 0;
    maxMonth = 35;
  }
  return {
    candidateLimit: pick(left.candidateLimit, right.candidateLimit),
    marginThreshold: pick(left.marginThreshold, right.marginThreshold),
    playouts: pick(left.playouts, right.playouts),
    minMonth,
    maxMonth,
  };
}

function withPlanner(genome: GenomeV4, planner: PlannerParams): GenomeV4 {
  return makeGenomeV4({ ...normalizeGenomeV4(genome.params), planner });
}

function genomeFile(genome: GenomeV4, path: string): void {
  writeFileSync(path, JSON.stringify({ id: genome.id, params: genome.params }, null, 2));
}

const evalCache = new Map<string, EvalResult>();

interface EvalResult {
  genomeId: string;
  score: {
    games: number;
    wins: number;
    losses: number;
    draws: number;
    failures: number;
    winRate: number;
    avgMargin: number;
  };
}

function runEval(genomePath: string, outPath: string): Promise<EvalResult> {
  const args = [
    'exec', 'tsx', '--tsconfig', 'tsconfig.runtime.json', 'scripts/evaluate-v4.ts',
    '--genome', genomePath, '--pairs', String(pairs), '--pair-start', '0',
    '--seed-base', String(seedBase), '--out', outPath,
  ];
  for (const spec of opponentArgs) args.push('--opponent', spec);
  return new Promise((resolvePromise, reject) => {
    const child = spawn('pnpm', args, { stdio: ['ignore', 'ignore', 'inherit'] });
    child.on('error', reject);
    child.on('exit', (code) => {
      if (code !== 0) {
        reject(new Error(`evaluate-v4 exited ${code} for ${genomePath}`));
        return;
      }
      const raw = JSON.parse(readFileSync(outPath, 'utf8')) as EvalResult;
      resolvePromise(raw);
    });
  });
}

async function evaluatePopulation(
  generation: number,
  population: readonly GenomeV4[],
): Promise<Array<{ genome: GenomeV4; result: EvalResult }>> {
  const jobs = population.map((genome, index) => ({ genome, index }));
  const outputs: Array<{ genome: GenomeV4; result: EvalResult } | undefined> = [];
  let next = 0;
  const runWorker = async (): Promise<void> => {
    while (next < jobs.length) {
      const job = jobs[next]!;
      next += 1;
      const cached = evalCache.get(job.genome.id);
      if (cached !== undefined) {
        outputs[job.index] = { genome: job.genome, result: cached };
        console.log(`gen=${generation} idx=${job.index} id=${job.genome.id} cached winRate=${cached.score.winRate.toFixed(3)} margin=${cached.score.avgMargin.toFixed(2)}`);
        continue;
      }
      const genomePath = resolve(outDir, `gen${generation}-${job.index}.json`);
      const scorePath = resolve(outDir, `gen${generation}-${job.index}-score.json`);
      genomeFile(job.genome, genomePath);
      const started = Date.now();
      const result = await runEval(genomePath, scorePath);
      evalCache.set(job.genome.id, result);
      outputs[job.index] = { genome: job.genome, result };
      console.log(
        `gen=${generation} idx=${job.index} id=${job.genome.id} winRate=${result.score.winRate.toFixed(3)} margin=${result.score.avgMargin.toFixed(2)} games=${result.score.games} elapsed=${((Date.now() - started) / 1000).toFixed(1)}s`,
      );
    }
  };
  await Promise.all(Array.from({ length: Math.min(workers, jobs.length) }, () => runWorker()));
  return outputs as Array<{ genome: GenomeV4; result: EvalResult }>;
}

function fitnessOf(result: EvalResult): number {
  return result.score.winRate + result.score.avgMargin * 0.005;
}

const startRaw = JSON.parse(readFileSync(resolve(startPath), 'utf8'));
const startInner = startRaw?.params ?? startRaw;
const startGenome = startInner?.schema === 3 ? genomeV4FromV3(startInner) : makeGenomeV4(startRaw);
mkdirSync(outDir, { recursive: true });

let population: GenomeV4[] = [startGenome];
for (let i = 1; i < populationSize; i += 1) {
  population.push(withPlanner(startGenome, mutatePlanner(startGenome.params.planner, 1)));
}

let best: { genome: GenomeV4; result: EvalResult } | null = null;
const history: Array<{ generation: number; entries: Array<{ id: string; planner: PlannerParams; fitness: number; winRate: number; avgMargin: number }> }> = [];

for (let generation = 0; generation < generations; generation += 1) {
  console.log(`=== generation ${generation} population=${population.length} pairs=${pairs} vs ${opponentSpecs.join(',')} ===`);
  const evaluated = await evaluatePopulation(generation, population);
  const ranked = [...evaluated].sort((a, b) => fitnessOf(b.result) - fitnessOf(a.result));
  for (const entry of ranked) {
    if (best === null || fitnessOf(entry.result) > fitnessOf(best.result)) best = entry;
  }
  history.push({
    generation,
    entries: ranked.map((entry) => ({
      id: entry.genome.id,
      planner: entry.genome.params.planner,
      fitness: fitnessOf(entry.result),
      winRate: entry.result.score.winRate,
      avgMargin: entry.result.score.avgMargin,
    })),
  });
  writeFileSync(resolve(outDir, `generation-${generation}.json`), JSON.stringify(history[history.length - 1], null, 2));
  const bestNow = best as { genome: GenomeV4; result: EvalResult };
  console.log(`generation ${generation} bestFitness=${fitnessOf(ranked[0]!.result).toFixed(4)} worldBest=${fitnessOf(bestNow.result).toFixed(4)} worldBestId=${bestNow.genome.id}`);

  if (generation + 1 < generations) {
    const elites = ranked.slice(0, Math.max(1, Math.floor(populationSize / 3))).map((entry) => entry.genome);
    const nextPopulation: GenomeV4[] = [...elites];
    while (nextPopulation.length < populationSize) {
      const parentA = ranked[rng.int(ranked.length)]!.genome;
      const parentB = ranked[rng.int(ranked.length)]!.genome;
      const childPlanner = rng.next() < 0.5
        ? mutatePlanner(parentA.params.planner, 1)
        : mutatePlanner(crossoverPlanner(parentA.params.planner, parentB.params.planner), 1);
      nextPopulation.push(withPlanner(parentA, childPlanner));
    }
    population = nextPopulation;
  }
}

if (best !== null) {
  const bestGenome = best.genome;
  writeFileSync(resolve(outDir, 'best.json'), JSON.stringify({ id: bestGenome.id, params: bestGenome.params }, null, 2));
  writeFileSync(
    resolve(outDir, 'result.json'),
    JSON.stringify(
      {
        start: startGenome.id,
        opponentName,
        pairs,
        seedBase,
        best: {
          id: bestGenome.id,
          params: bestGenome.params,
          score: best.result.score,
          fitness: fitnessOf(best.result),
        },
        history,
      },
      null,
      2,
    ),
  );
  console.log(`wrote ${outDir}/best.json (id=${bestGenome.id}, planner=${JSON.stringify(bestGenome.params.planner)})`);
}
