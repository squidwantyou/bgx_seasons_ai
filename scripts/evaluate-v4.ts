/**
 * Evaluate a v4 (planner) genome against v3 opponents.
 *
 * Sharding: pass --pairs / --pair-start to evaluate a contiguous pair range.
 * A "pair" plays each opponent twice (focus seat 0 and 1) on the same seed.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { evaluateGenomeV4 } from '../src/evo/evaluate.js';
import { loadStartGenome } from '../src/evo/evolve-v3.js';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import { genomeV4FromV3, makeGenomeV4 } from '../src/policy/schema4.js';

function arg(name: string, fallback?: string): string {
  const index = process.argv.indexOf(`--${name}`);
  if (index >= 0 && index + 1 < process.argv.length) return process.argv[index + 1]!;
  if (fallback !== undefined) return fallback;
  throw new Error(`missing --${name}`);
}

const genomePath = arg('genome');
const pairs = Number(arg('pairs', '1'));
const pairStart = Number(arg('pair-start', '0'));
const seedBase = Number(arg('seed-base'));
const out = arg('out');

const rawGenome = JSON.parse(readFileSync(genomePath, 'utf8'));
const inner = rawGenome?.params ?? rawGenome;
const genome = inner?.schema === 3 ? genomeV4FromV3(inner) : makeGenomeV4(rawGenome);
const opponentArgs = process.argv.flatMap((value, index) =>
  value === '--opponent' && process.argv[index + 1] ? [process.argv[index + 1]!] : [],
);
const opponents = opponentArgs.map((spec) => {
  const [name, path] = spec.includes('=') ? spec.split('=', 2) : [spec, spec];
  const loaded = loadStartGenome(path!);
  return {
    name: name!,
    policy: new HeuristicPolicyV3(loaded.params),
  };
});
if (opponents.length === 0) throw new Error('at least one --opponent name=path required');

const score = evaluateGenomeV4(genome, {
  games: pairs * 2 * opponents.length,
  seedBase: seedBase + pairStart,
  opponents,
  computeHashes: false,
});
writeFileSync(out, JSON.stringify({ genomeId: genome.id, pairs, pairStart, score }));
console.log(JSON.stringify({ genomeId: genome.id, pairs, pairStart, games: score.games, wins: score.wins, losses: score.losses, draws: score.draws, failures: score.failures, winRate: score.winRate, avgMargin: score.avgMargin, byOpponent: score.byOpponent }));
