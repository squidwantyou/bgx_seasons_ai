/**
 * Genome v3 联赛（head-to-head）进化 CLI。
 *
 * 例：
 *   tsx --tsconfig tsconfig.runtime.json scripts/evolve-league.ts \
 *     --out-dir data/evolve-league/r1 \
 *     --start data/evolve-v3/champion.json \
 *     --opponents data/evolve-league/r2/champion.json \
 *     --series-opponents data/evolve-v3/champion.json,data/evolve-league/r2/champion.json \
 *     --population 64 --games 96 --generations 30 --workers 8 \
 *     --worker-path dist-bundle/evolve-league-worker.mjs
 */
import { resolve } from 'node:path';
import { loadStartGenome } from '../src/evo/evolve-v3.js';
import { runLeagueEvolution, type LeagueFitnessMode } from '../src/evo/evolve-league.js';

interface Args {
  outDir: string;
  start: string;
  opponents: string[];
  seriesOpponents: string[];
  population: number;
  games: number;
  generations: number;
  seedBase: number;
  validationGames: number;
  validationSeedBase: number;
  elite: number;
  tournament: number;
  sigma: number;
  workers: number;
  workerPath: string;
  resume: boolean;
  generationsLimit?: number;
  minWinRate: number;
  fitnessMode: LeagueFitnessMode;
}

function parseArgs(argv: readonly string[]): Args {
  const args: Args = {
    outDir: 'data/evolve-league/r1',
    start: 'data/evolve-v3/champion.json',
    opponents: [],
    seriesOpponents: [],
    population: 64,
    games: 96,
    generations: 30,
    seedBase: 1,
    validationGames: 1000,
    validationSeedBase: 200_000,
    elite: 4,
    tournament: 3,
    sigma: 1,
    workers: 8,
    workerPath: 'dist-bundle/evolve-league-worker.mjs',
    resume: false,
    minWinRate: 0.55,
    fitnessMode: 'average',
  };
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    const value = argv[index + 1];
    switch (flag) {
      case '--out-dir':
        args.outDir = String(value);
        index += 1;
        break;
      case '--start':
        args.start = String(value);
        index += 1;
        break;
      case '--opponents':
        args.opponents = String(value ?? '')
          .split(',')
          .map((item) => item.trim())
          .filter((item) => item.length > 0);
        index += 1;
        break;
      case '--series-opponents':
        args.seriesOpponents = String(value ?? '')
          .split(',')
          .map((item) => item.trim())
          .filter((item) => item.length > 0);
        index += 1;
        break;
      case '--population':
        args.population = Number(value);
        index += 1;
        break;
      case '--games':
        args.games = Number(value);
        index += 1;
        break;
      case '--generations':
        args.generations = Number(value);
        index += 1;
        break;
      case '--seed-base':
        args.seedBase = Number(value);
        index += 1;
        break;
      case '--validation-games':
        args.validationGames = Number(value);
        index += 1;
        break;
      case '--validation-seed-base':
        args.validationSeedBase = Number(value);
        index += 1;
        break;
      case '--elite':
        args.elite = Number(value);
        index += 1;
        break;
      case '--tournament':
        args.tournament = Number(value);
        index += 1;
        break;
      case '--sigma':
        args.sigma = Number(value);
        index += 1;
        break;
      case '--workers':
        args.workers = Number(value);
        index += 1;
        break;
      case '--worker-path':
        args.workerPath = String(value);
        index += 1;
        break;
      case '--generations-limit':
        args.generationsLimit = Number(value);
        index += 1;
        break;
      case '--min-win-rate':
        args.minWinRate = Number(value);
        index += 1;
        break;
      case '--fitness-mode': {
        const mode = String(value ?? '');
        if (mode !== 'average' && mode !== 'series-min') {
          throw new Error(`未知 fitness-mode：${mode}（可选 average / series-min）`);
        }
        args.fitnessMode = mode;
        index += 1;
        break;
      }
      case '--resume':
        args.resume = true;
        break;
      default:
        throw new Error(`未知参数：${String(flag)}`);
    }
  }
  return args;
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const start = loadStartGenome(resolve(args.start));
  const opponents = args.opponents.length > 0 ? args.opponents.map((path) => resolve(path)) : [resolve(args.start)];
  const seriesOpponents =
    args.seriesOpponents.length > 0
      ? args.seriesOpponents.map((path) => resolve(path))
      : opponents;
  console.log(
    JSON.stringify({
      event: 'start',
      outDir: args.outDir,
      startGenome: start.id,
      opponents,
      seriesOpponents,
      population: args.population,
      games: args.games,
      generations: args.generations,
      seedBase: args.seedBase,
      validationGames: args.validationGames,
      validationSeedBase: args.validationSeedBase,
      sigma: args.sigma,
      workers: args.workers,
      workerPath: args.workerPath,
      resume: args.resume,
      minWinRate: args.minWinRate,
      fitnessMode: args.fitnessMode,
    }),
  );
  const result = await runLeagueEvolution({
    outDir: args.outDir,
    startGenome: start,
    opponents,
    seriesOpponents,
    population: args.population,
    gamesPerGenome: args.games,
    generations: args.generations,
    trainSeedBase: args.seedBase,
    validationSeedBase: args.validationSeedBase,
    validationGames: args.validationGames,
    eliteCount: args.elite,
    tournamentSize: args.tournament,
    sigmaScale: args.sigma,
    workers: args.workers,
    workerPath: resolve(args.workerPath),
    minWinRate: args.minWinRate,
    fitnessMode: args.fitnessMode,
    resume: args.resume,
    ...(args.generationsLimit === undefined ? {} : { generationsLimit: args.generationsLimit }),
    onProgress: (progress) => {
      console.log(JSON.stringify({ event: 'progress', ...progress }));
    },
  });
  console.log(
    JSON.stringify({
      event: 'done',
      champion: result.champion.id,
      accepted: result.accepted,
      validation: result.validation,
      candidateValidation: result.record.candidateValidation,
      baselineValidation: result.record.baselineValidation,
      round: result.record,
      championPath: result.championPath,
    }),
  );
}

main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
