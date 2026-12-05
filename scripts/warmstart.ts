/**
 * Genome v3 Stage 0 warm start。
 *
 * 用 heuristic-v1 对 random/greedy 跑训练 seed，统计“牌 × 季节”分差，
 * 生成 cardTime/timeBias 初始值。单进程顺序执行，不保留 trace。
 *
 * 例：pnpm warmstart --games 10000 --seed-base 1 --out-dir data/warmstart
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { assertEngineLock } from '../src/contract/engine-lock.js';
import { loadConfig } from '../src/config.js';
import { evaluateGenomeV3 } from '../src/evo/evaluate.js';
import { defaultGenomeV3Params, makeGenomeV3 } from '../src/policy/schema3.js';
import { assertTrainingSeedRange, runWarmStart, type WarmStartOpponentMode, type WarmStartReport } from '../src/policy/warmstart.js';

interface Args {
  games: number;
  seedBase: number;
  opponent: WarmStartOpponentMode;
  maxSteps: number;
  outDir: string;
  validate: boolean;
  validationGames: number;
  validationSeedBase: number;
}

function parseArgs(argv: readonly string[]): Args {
  const args: Args = {
    games: 10_000,
    seedBase: 1,
    opponent: 'mixed',
    maxSteps: 5000,
    outDir: 'data/warmstart',
    validate: true,
    validationGames: 1000,
    validationSeedBase: 200_000,
  };
  for (let index = 0; index < argv.length; index += 1) {
    const flag = argv[index];
    const value = argv[index + 1];
    switch (flag) {
      case '--games':
        args.games = Number(value);
        index += 1;
        break;
      case '--seed-base':
        args.seedBase = Number(value);
        index += 1;
        break;
      case '--opponent': {
        const mode = String(value);
        if (mode !== 'mixed' && mode !== 'random' && mode !== 'greedy') throw new Error(`--opponent 非法：${mode}`);
        args.opponent = mode;
        index += 1;
        break;
      }
      case '--max-steps':
        args.maxSteps = Number(value);
        index += 1;
        break;
      case '--out-dir':
        args.outDir = String(value);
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
      case '--no-validate':
        args.validate = false;
        break;
      default:
        throw new Error(`未知参数：${flag}`);
    }
  }
  if (!Number.isInteger(args.games) || args.games < 2 || args.games % 2 !== 0) {
    throw new Error('--games 必须是 >=2 的偶数（每个 seed 跑两个座位）');
  }
  if (!Number.isInteger(args.maxSteps) || args.maxSteps < 1000) throw new Error('--max-steps 需 >=1000');
  if (!Number.isInteger(args.validationGames) || args.validationGames < 2) throw new Error('--validation-games 需 >=2');
  assertTrainingSeedRange(args.seedBase, args.games);
  return args;
}

function writeJson(path: string, value: unknown): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `${JSON.stringify(value, null, 2)}\n`, { encoding: 'utf8', mode: 0o600 });
}

const args = parseArgs(process.argv.slice(2));
const outDir = resolve(args.outDir);
const config = loadConfig();
await assertEngineLock(resolve('engine.lock.json'), config.engineDir);

console.log(
  JSON.stringify({
    event: 'warmstart.start',
    games: args.games,
    seedBase: args.seedBase,
    opponent: args.opponent,
    maxSteps: args.maxSteps,
    pid: process.pid,
  }),
);

const started = performance.now();
const result = runWarmStart({
  games: args.games,
  seedBase: args.seedBase,
  opponentMode: args.opponent,
  maxSteps: args.maxSteps,
  onProgress: (progress) => {
    const elapsedSec = Math.round(progress.elapsedMs / 1000);
    const rate = progress.games > 0 ? progress.elapsedMs / progress.games : 0;
    const etaSec = Math.round((rate * (progress.totalGames - progress.games)) / 1000);
    console.log(
      JSON.stringify({
        event: 'warmstart.progress',
        games: progress.games,
        total: progress.totalGames,
        elapsedSec,
        etaSec,
        rssMb: progress.rssMb,
        observations: progress.totalObservations,
      }),
    );
  },
});

const genomePath = resolve(outDir, 'genome.json');
const reportPath = resolve(outDir, 'report.json');
const report: WarmStartReport & { validation?: unknown; elapsedSec: number } = {
  ...result.report,
  elapsedSec: Math.round((performance.now() - started) / 1000),
};

if (args.validate) {
  const defaultGenome = makeGenomeV3(defaultGenomeV3Params());
  const seeds = { games: args.validationGames, seedBase: args.validationSeedBase };
  const baseline = evaluateGenomeV3(defaultGenome, seeds);
  const warm = evaluateGenomeV3(result.genome, seeds);
  report.validation = {
    games: args.validationGames,
    seedBase: args.validationSeedBase,
    default: { winRate: baseline.winRate, byOpponent: baseline.byOpponent, avgMargin: baseline.avgMargin },
    warm: { winRate: warm.winRate, byOpponent: warm.byOpponent, avgMargin: warm.avgMargin },
  };
  console.log(
    JSON.stringify({
      event: 'warmstart.validation',
      defaultWinRate: baseline.winRate,
      warmWinRate: warm.winRate,
      delta: warm.winRate - baseline.winRate,
      defaultByOpponent: baseline.byOpponent,
      warmByOpponent: warm.byOpponent,
      rssMb: Math.round(process.memoryUsage().rss / 1024 / 1024),
    }),
  );
}

writeJson(genomePath, result.genome.params);
writeJson(reportPath, report);
console.log(
  JSON.stringify({
    event: 'warmstart.done',
    id: result.genome.id,
    genome: genomePath,
    report: reportPath,
    elapsedSec: report.elapsedSec,
    rssMb: Math.round(process.memoryUsage().rss / 1024 / 1024),
  }),
);
