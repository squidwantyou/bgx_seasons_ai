/**
 * P5 CLI：进化自对弈。
 *
 * 例：pnpm evolve --generations 10 --population 8 --games 12 --seed evo1
 */
import { resolve } from 'node:path';
import { loadEngineInfo, runEvolution } from '../src/evo/evolve.js';

interface Args {
  generations: number;
  population: number;
  games: number;
  validationGames: number;
  seed: string;
  resume: boolean;
  outDir: string;
}

function parseArgs(argv: readonly string[]): Args {
  const args: Args = {
    generations: 10,
    population: 8,
    games: 12,
    validationGames: 40,
    seed: 'evo1',
    resume: false,
    outDir: 'data/evo',
  };
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    const value = argv[index + 1];
    switch (flag) {
      case '--generations':
        args.generations = Number(value);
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
      case '--validation-games':
        args.validationGames = Number(value);
        index += 1;
        break;
      case '--seed':
        args.seed = String(value);
        index += 1;
        break;
      case '--out-dir':
        args.outDir = String(value);
        index += 1;
        break;
      case '--resume':
        args.resume = true;
        break;
      default:
        throw new Error(`未知参数：${flag}`);
    }
  }
  if (!Number.isInteger(args.generations) || args.generations < 1) throw new Error('--generations 需正整数');
  if (!Number.isInteger(args.population) || args.population < 2) throw new Error('--population 需 ≥2');
  if (!Number.isInteger(args.games) || args.games < 4) throw new Error('--games 需 ≥4');
  return args;
}

const args = parseArgs(process.argv.slice(2));
const outDir = resolve(args.outDir);
const result = runEvolution({
  seed: args.seed,
  generations: args.generations,
  populationSize: args.population,
  gamesPerGenome: args.games,
  validationGames: args.validationGames,
  trainSeedBase: 1,
  validationSeedBase: 200_000,
  checkpointPath: resolve(outDir, 'checkpoint.json'),
  metricsPath: resolve(outDir, 'metrics.jsonl'),
  summaryPath: resolve(outDir, 'summary.json'),
  championPath: resolve(outDir, 'champion.json'),
  hallOfFamePath: resolve(outDir, 'hall-of-fame.json'),
  resume: args.resume,
  eliteCount: 2,
  tournamentSize: 3,
  mutationSigma: 0.25,
  engine: loadEngineInfo(),
  onProgress: (message) => console.log(message),
});
console.log(
  JSON.stringify(
    {
      seed: args.seed,
      championId: result.champion.id,
      trainWinRate: result.championScore.winRate,
      validation: result.validation,
      generations: result.history.length,
    },
    null,
    2,
  ),
);
