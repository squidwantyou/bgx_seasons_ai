/**
 * Evaluate a v3 genome against random/greedy or another v3 genome.
 * Usage:
 *   tsx --tsconfig tsconfig.runtime.json scripts/evaluate-v3.ts \
 *     --genome data/bga/genome-human-4.json --opponent champion --games 500 --seed bga-eval
 */
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';

import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';

import { runA2Game } from '../src/engine/a2.js';
import { GreedyPolicy } from '../src/policy/greedy.js';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import { RandomLegalPolicy } from '../src/policy/random.js';
import type { GenomeV3Params } from '../src/policy/schema3.js';
import type { SeasonsPolicy } from '../src/policy/types.js';

function arg(name: string, fallback: string): string {
  const i = process.argv.indexOf(name);
  return i >= 0 && process.argv[i + 1] ? String(process.argv[i + 1]) : fallback;
}

function intArg(name: string, fallback: number): number {
  const value = Number(arg(name, String(fallback)));
  if (!Number.isInteger(value) || value < 1) throw new Error(`${name} 必须是正整数`);
  return value;
}

async function loadParams(path: string): Promise<GenomeV3Params> {
  const raw = JSON.parse(await readFile(path, 'utf8')) as { params?: GenomeV3Params };
  if (!raw.params) throw new Error(`${path} 没有 params`);
  return raw.params;
}

const genomePath = arg('--genome', 'data/evolve-v3/champion.json');
const opponentName = arg('--opponent', 'champion');
const games = intArg('--games', 500);
const seed = arg('--seed', 'bga-eval');
const maxSteps = intArg('--max-steps', 2000);
const out = arg('--out', `data/bga/eval-${opponentName}.json`);
const opponentLegacyDraft = process.argv.includes('--opponent-legacy-draft');

const params = await loadParams(genomePath);
const candidate = new HeuristicPolicyV3(params);
const opponent: SeasonsPolicy =
  opponentName === 'random'
    ? new RandomLegalPolicy()
    : opponentName === 'greedy'
      ? new GreedyPolicy()
      : opponentName === 'champion'
        ? new HeuristicPolicyV3(await loadParams('data/evolve-v3/champion.json'), { draftPrior: !opponentLegacyDraft })
        : new HeuristicPolicyV3(await loadParams(opponentName), { draftPrior: !opponentLegacyDraft });

let wins = 0;
let losses = 0;
let draws = 0;
let failures = 0;
const startedAt = performance.now();

for (let i = 0; i < games; i += 1) {
  const candidateSeat = i % 2;
  const duel: SeasonsPolicy = {
    id: `${candidate.id}-vs-${opponent.id}`,
    decide(view: SeasonsGameView, candidates: readonly SeasonsAction[], ctx) {
      return (ctx.seat === candidateSeat ? candidate : opponent).decide(view, candidates, ctx);
    },
  };
  try {
    const result = runA2Game({
      seed: `${seed}:${i}`,
      policy: duel,
      maxSteps,
      computeHashes: false,
    });
    if (result.winner === null) draws += 1;
    else if (result.winner === candidateSeat) wins += 1;
    else losses += 1;
  } catch (error) {
    failures += 1;
    process.stderr.write(`game ${i} failed: ${(error as Error).message}\n`);
  }
}

const summary = {
  genome: genomePath,
  opponent: opponent.id,
  games,
  seed,
  wins,
  losses,
  draws,
  failures,
  winRate: Number((((wins + draws * 0.5) / games) * 100).toFixed(2)),
  durationMs: Math.round(performance.now() - startedAt),
};
await mkdir(dirname(out), { recursive: true });
await writeFile(out, `${JSON.stringify(summary, null, 2)}\n`);
process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
