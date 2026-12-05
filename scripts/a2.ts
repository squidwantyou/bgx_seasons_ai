/**
 * A2 自对弈批跑。
 * 用法：tsx --tsconfig tsconfig.runtime.json scripts/a2.ts --games 100 --seed a2 --out data/a2.json
 */
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { describeError } from '../src/errors.js';
import { runA2Game, type A2GameResult } from '../src/engine/a2.js';
import { RandomLegalPolicy } from '../src/policy/random.js';

interface Args {
  games: number;
  seed: string;
  maxSteps: number;
  out: string | null;
  keepTrace: boolean;
}

function parseArgs(argv: readonly string[]): Args {
  let games = 100;
  let seed = 'a2';
  let maxSteps = 20_000;
  let out: string | null = null;
  let keepTrace = false;

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const next = (): string => {
      const value = argv[i + 1];
      if (value === undefined) throw new Error(`参数 ${arg} 缺少值`);
      i += 1;
      return value;
    };
    switch (arg) {
      case '--games':
        games = Number(next());
        break;
      case '--seed':
        seed = next();
        break;
      case '--max-steps':
        maxSteps = Number(next());
        break;
      case '--out':
        out = next();
        break;
      case '--keep-trace':
        keepTrace = true;
        break;
      default:
        throw new Error(`未知参数：${arg}`);
    }
  }
  if (!Number.isInteger(games) || games < 1) throw new Error('--games 必须是正整数');
  if (!Number.isInteger(maxSteps) || maxSteps < 1) throw new Error('--max-steps 必须是正整数');
  return { games, seed, maxSteps, out, keepTrace };
}

interface Failure {
  game: number;
  seed: string;
  error: string;
}

function summarize(results: readonly A2GameResult[], failures: readonly Failure[], startedAt: number): Record<string, unknown> {
  const wins = [0, 0];
  let draws = 0;
  let totalSteps = 0;
  let maxSteps = 0;
  for (const result of results) {
    totalSteps += result.steps;
    maxSteps = Math.max(maxSteps, result.steps);
    if (result.draw) draws += 1;
    else if (result.winner !== null) wins[result.winner] = (wins[result.winner] ?? 0) + 1;
  }
  return {
    games: results.length + failures.length,
    ok: results.length,
    failed: failures.length,
    wins,
    draws,
    totalSteps,
    avgSteps: results.length > 0 ? Number((totalSteps / results.length).toFixed(2)) : 0,
    maxSteps,
    durationMs: Math.round(performance.now() - startedAt),
    failures,
  };
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const policy = new RandomLegalPolicy();
  const startedAt = performance.now();
  const results: A2GameResult[] = [];
  const failures: Failure[] = [];

  for (let game = 0; game < args.games; game += 1) {
    const seed = `${args.seed}:${game}`;
    try {
      results.push(runA2Game({ seed, policy, maxSteps: args.maxSteps, keepTrace: args.keepTrace }));
    } catch (error) {
      failures.push({ game, seed, error: JSON.stringify(describeError(error)) });
      process.stderr.write(`game ${game} failed: ${describeError(error)}\n`);
    }
    if ((game + 1) % 50 === 0 || game + 1 === args.games) {
      process.stderr.write(`progress ${game + 1}/${args.games} failures=${failures.length}\n`);
    }
  }

  const summary = summarize(results, failures, startedAt);
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);

  if (args.out) {
    const outPath = resolve(args.out);
    await mkdir(dirname(outPath), { recursive: true });
    await writeFile(
      outPath,
      `${JSON.stringify({ args, summary, results: results.map(({ trace, ...rest }) => rest) }, null, 2)}\n`,
      'utf8',
    );
    process.stderr.write(`wrote ${outPath}\n`);
  }

  if (failures.length > 0) process.exitCode = 1;
}

await main();
