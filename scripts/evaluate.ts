/**
 * P4 评估：heuristic-v1 对 baseline 的胜率与决策耗时。
 *
 * 用法：tsx --tsconfig tsconfig.runtime.json scripts/evaluate.ts \
 *   --games 1000 --seed p4 --opponent random
 */
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { runA2Game } from '../src/engine/a2.js';
import { HeuristicPolicy } from '../src/policy/heuristic.js';
import { RandomLegalPolicy } from '../src/policy/random.js';
import { GreedyPolicy } from '../src/policy/greedy.js';
import type { SeasonsPolicy } from '../src/policy/types.js';

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? String(process.argv[index + 1]) : fallback;
}

function intArg(name: string, fallback: number): number {
  const value = Number(arg(name, String(fallback)));
  if (!Number.isInteger(value) || value < 1) throw new Error(`${name} 必须是正整数`);
  return value;
}

const games = intArg('--games', 1000);
const seed = arg('--seed', 'p4');
const opponentName = arg('--opponent', 'random');
const out = arg('--out', `data/eval-${opponentName}.json`);

const opponent: SeasonsPolicy =
  opponentName === 'random'
    ? new RandomLegalPolicy()
    : opponentName === 'greedy'
      ? new GreedyPolicy()
      : (() => {
          throw new Error(`未知 baseline: ${opponentName}`);
        })();

const heuristic = new HeuristicPolicy();
const durations: number[] = [];
let failures = 0;
let wins = 0;
let draws = 0;
let losses = 0;
const startedAt = performance.now();

for (let i = 0; i < games; i += 1) {
  const heuristicSeat = i % 2;
  const timed: SeasonsPolicy = {
    id: heuristic.id,
    decide(view: SeasonsGameView, candidates: readonly SeasonsAction[], ctx) {
      const start = performance.now();
      const decision = heuristic.decide(view, candidates, ctx);
      durations.push(performance.now() - start);
      return decision;
    },
  };
  const duel: SeasonsPolicy = {
    id: `${heuristic.id}-vs-${opponent.id}`,
    decide(view, candidates, ctx) {
      return (ctx.seat === heuristicSeat ? timed : opponent).decide(view, candidates, ctx);
    },
  };
  try {
    const result = runA2Game({ seed: `${seed}:${i}`, policy: duel, maxSteps: 5000 });
    if (result.winner === null) draws += 1;
    else if (result.winner === heuristicSeat) wins += 1;
    else losses += 1;
  } catch (error) {
    failures += 1;
    process.stderr.write(`game ${i} failed: ${(error as Error).message}\n`);
  }
}

durations.sort((a, b) => a - b);
const percentile = (p: number): number =>
  durations.length === 0 ? 0 : durations[Math.min(durations.length - 1, Math.floor((p / 100) * durations.length))] ?? 0;
const summary = {
  games,
  seed,
  opponent: opponent.id,
  wins,
  losses,
  draws,
  failures,
  winRate: Number((((wins + draws * 0.5) / games) * 100).toFixed(2)),
  decisions: durations.length,
  decisionMs: {
    mean: Number((durations.reduce((total, value) => total + value, 0) / Math.max(1, durations.length)).toFixed(3)),
    p50: Number(percentile(50).toFixed(3)),
    p95: Number(percentile(95).toFixed(3)),
    p99: Number(percentile(99).toFixed(3)),
    max: Number((durations[durations.length - 1] ?? 0).toFixed(3)),
  },
  durationMs: Math.round(performance.now() - startedAt),
};

const { mkdir, writeFile } = await import('node:fs/promises');
const { dirname } = await import('node:path');
await mkdir(dirname(out), { recursive: true });
await writeFile(out, `${JSON.stringify(summary, null, 2)}\n`);
process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
