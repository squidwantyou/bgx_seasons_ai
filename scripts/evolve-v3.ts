/**
 * Stage A–E 分阶段进化 CLI。
 *
 * 例：pnpm evolve:v3 --resume
 *     pnpm evolve:v3 --generations-limit 1 --population 4 --games 4
 */
import { resolve } from 'node:path';
import { loadConfig } from '../src/config.js';
import { assertEngineLock } from '../src/contract/engine-lock.js';
import { loadStartGenome, runEvolutionV3, V3_STAGES, type StageId } from '../src/evo/evolve-v3.js';

interface Args {
  outDir: string;
  warmstart: string;
  population: number;
  games: number;
  seedBase: number;
  validationGames: number;
  validationSeedBase: number;
  resume: boolean;
  generationsLimit?: number;
  stages: StageId[];
}

function parseArgs(argv: readonly string[]): Args {
  const args: Args = {
    outDir: 'data/evolve-v3',
    warmstart: 'data/warmstart/genome.json',
    population: 32,
    games: 64,
    seedBase: 1,
    validationGames: 1000,
    validationSeedBase: 200_000,
    resume: false,
    stages: ['A', 'B', 'C', 'D', 'E'],
  };
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    const value = argv[index + 1];
    switch (flag) {
      case '--out-dir':
        args.outDir = String(value);
        index += 1;
        break;
      case '--warmstart':
        args.warmstart = String(value);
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
      case '--generations-limit':
        args.generationsLimit = Number(value);
        index += 1;
        break;
      case '--stages': {
        const requested = String(value ?? '').split(',').map((item) => item.trim().toUpperCase());
        const valid = V3_STAGES.map((stage) => stage.id);
        const selected = requested.filter((item): item is StageId => (valid as string[]).includes(item));
        if (selected.length !== requested.length || selected.length === 0) {
          throw new Error(`--stages 非法：${String(value)}，可选 ${valid.join(',')}`);
        }
        args.stages = selected;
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
  const config = loadConfig(process.env, { cwd: process.cwd() });
  await assertEngineLock('engine.lock.json', config.engineDir);
  const allStages = V3_STAGES.filter((stage) => args.stages.includes(stage.id));
  const startGenome = loadStartGenome(args.warmstart);
  console.log(
    JSON.stringify({
      event: 'start',
      outDir: args.outDir,
      startGenome: startGenome.id,
      stages: allStages.map((stage) => ({ id: stage.id, groups: stage.groups, generations: stage.generations })),
      population: args.population,
      gamesPerGenome: args.games,
      seedBase: args.seedBase,
      validationGames: args.validationGames,
      validationSeedBase: args.validationSeedBase,
      resume: args.resume,
    }),
  );
  const result = runEvolutionV3({
    outDir: args.outDir,
    startGenome,
    stages: allStages,
    population: args.population,
    gamesPerGenome: args.games,
    trainSeedBase: args.seedBase,
    validationSeedBase: args.validationSeedBase,
    validationGames: args.validationGames,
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
      validation: result.validation,
      history: result.history,
      championPath: result.championPath,
    }),
  );
}

main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
