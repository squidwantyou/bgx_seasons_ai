/**
 * Genome v5 联赛 GA 的本地 CLI。
 *
 * 用法（本地 pilot）：
 *   pnpm evolve:v5 -- --out-dir data/evolve-v5/pilot-1 \
 *     --start data/evolve-v5/start-macau-current-dice.json \
 *     --start data/evolve-v5/start-macau-old-dice.json \
 *     --opponents data/evolve-league-r5-champion.json,data/evolve-league-r6-candidate.json \
 *     --validation-opponents data/evolve-league-r6-candidate.json \
 *     --population 12 --games 240 --generations 5 --hard-seed-count 3
 */
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { loadV5Genome, runV5League, type V5FitnessMode } from '../src/evo/evolve-v5.js';

interface Args {
  outDir: string;
  starts: string[];
  opponents: string[];
  validationOpponents: string[];
  population: number;
  games: number;
  generations: number;
  seedBase: number;
  validationSeedBase: number;
  validationGames: number;
  elite: number;
  tournament: number;
  sigma: number;
  minWinRate: number;
  fitnessMode: V5FitnessMode;
  hardSeedCount: number;
  hardSeedAttempts: number;
}

function parseList(value: string | undefined): string[] {
  return (value ?? '')
    .split(',')
    .map((item) => item.trim())
    .filter((item) => item.length > 0);
}

function parseArgs(argv: readonly string[]): Args {
  const args: Args = {
    outDir: 'data/evolve-v5/pilot',
    starts: [
      'data/evolve-v5/start-macau-current-dice.json',
      'data/evolve-v5/start-macau-old-dice.json',
    ],
    opponents: [
      'data/evolve-league-r5-champion.json',
      'data/evolve-league-r6-candidate.json',
    ],
    validationOpponents: ['data/evolve-league-r6-candidate.json'],
    population: 12,
    games: 240,
    generations: 5,
    seedBase: 11_000_000,
    validationSeedBase: 12_000_000,
    validationGames: 600,
    elite: 4,
    tournament: 3,
    sigma: 1,
    minWinRate: 0.53,
    fitnessMode: 'series-min',
    hardSeedCount: 3,
    hardSeedAttempts: 80,
  };
  let startsExplicit = false;
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    const value = argv[index + 1];
    if (flag === '--') continue;
    switch (flag) {
      case '--out-dir':
        args.outDir = String(value);
        index += 1;
        break;
      case '--start':
        args.starts = startsExplicit ? [...args.starts, ...parseList(value)] : parseList(value);
        startsExplicit = true;
        index += 1;
        break;
      case '--opponents':
        args.opponents = parseList(value);
        index += 1;
        break;
      case '--validation-opponents':
        args.validationOpponents = parseList(value);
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
      case '--validation-seed-base':
        args.validationSeedBase = Number(value);
        index += 1;
        break;
      case '--validation-games':
        args.validationGames = Number(value);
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
      case '--min-win-rate':
        args.minWinRate = Number(value);
        index += 1;
        break;
      case '--hard-seed-count':
        args.hardSeedCount = Number(value);
        index += 1;
        break;
      case '--hard-seed-attempts':
        args.hardSeedAttempts = Number(value);
        index += 1;
        break;
      case '--fitness-mode': {
        const mode = String(value ?? '');
        if (mode !== 'average' && mode !== 'series-min') {
          throw new Error(`未知 fitness-mode：${mode}`);
        }
        args.fitnessMode = mode;
        index += 1;
        break;
      }
      default:
        throw new Error(`未知参数：${String(flag)}`);
    }
  }
  return args;
}

function main(): void {
  const args = parseArgs(process.argv.slice(2));
  const outDir = resolve(args.outDir);
  if (existsSync(resolve(outDir, 'summary.json'))) {
    throw new Error(`输出现场已存在，换一个新的 --out-dir：${outDir}`);
  }
  const starts = args.starts.map((path) => loadV5Genome(resolve(path)));
  console.log(
    JSON.stringify({
      event: 'start',
      outDir,
      starts: starts.map((genome) => genome.id),
      opponents: args.opponents,
      validationOpponents: args.validationOpponents,
      population: args.population,
      games: args.games,
      generations: args.generations,
      seedBase: args.seedBase,
      validationSeedBase: args.validationSeedBase,
      validationGames: args.validationGames,
      elite: args.elite,
      tournament: args.tournament,
      sigma: args.sigma,
      fitnessMode: args.fitnessMode,
      hardSeedCount: args.hardSeedCount,
      hardSeedAttempts: args.hardSeedAttempts,
    }),
  );
  const result = runV5League({
    outDir,
    startGenomes: starts,
    opponents: args.opponents.map((path) => resolve(path)),
    validationOpponents: args.validationOpponents.map((path) => resolve(path)),
    population: args.population,
    gamesPerGenome: args.games,
    generations: args.generations,
    trainSeedBase: args.seedBase,
    validationSeedBase: args.validationSeedBase,
    validationGames: args.validationGames,
    eliteCount: args.elite,
    tournamentSize: args.tournament,
    sigmaScale: args.sigma,
    minWinRate: args.minWinRate,
    fitnessMode: args.fitnessMode,
    hardSeedCount: args.hardSeedCount,
    hardSeedAttempts: args.hardSeedAttempts,
    onProgress: (progress) => console.log(JSON.stringify({ event: 'progress', ...progress })),
  });
  console.log(
    JSON.stringify({
      event: 'done',
      accepted: result.accepted,
      candidate: result.champion.id,
      validation: result.validation,
      baselineValidation: result.baselineValidation,
      seriesChecks: result.seriesChecks,
      outDir,
    }),
  );
}

main();
