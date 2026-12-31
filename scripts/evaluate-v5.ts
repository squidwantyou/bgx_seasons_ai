/**
 * 评估 v5（heuristic-v5）对 v3 / random / greedy 的公平强度。
 *
 * 用法：
 *   pnpm evaluate:v5 -- --genome data/evolve-v5/start.json \
 *     --pairs 300 --seed-base 670000 \
 *     --opponent r5=data/evolve-league-r5-champion.json
 *
 * `--pairs N` 表示每个对手打 N 个 seed × 两个座位。
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { evaluateGenomeV5, type OpponentSpec } from '../src/evo/evaluate.js';
import { GreedyPolicy } from '../src/policy/greedy.js';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import { RandomLegalPolicy } from '../src/policy/random.js';
import { makeGenomeV3, type GenomeV3Params } from '../src/policy/schema3.js';
import { makeGenomeV5 } from '../src/policy/schema5.js';

function arg(name: string, fallback?: string): string {
  const index = process.argv.indexOf(`--${name}`);
  if (index >= 0 && index + 1 < process.argv.length) return process.argv[index + 1]!;
  if (fallback !== undefined) return fallback;
  throw new Error(`missing --${name}`);
}

function intArg(name: string, fallback: number): number {
  const value = Number(arg(name, String(fallback)));
  if (!Number.isInteger(value) || value < 1) throw new Error(`${name} 必须是正整数`);
  return value;
}

function loadV3(path: string): GenomeV3Params {
  const raw = JSON.parse(readFileSync(path, 'utf8')) as { params?: GenomeV3Params };
  return makeGenomeV3(raw.params ?? (raw as unknown as GenomeV3Params)).params;
}

const genomePath = resolve(arg('genome', 'data/evolve-v5/start.json'));
const pairs = intArg('pairs', 100);
const pairStart = Number(arg('pair-start', '0'));
const seedBase = Number(arg('seed-base', '700000'));
const out = process.argv.includes('--out') ? resolve(arg('out')) : undefined;
const rawGenome = JSON.parse(readFileSync(genomePath, 'utf8')) as { params?: unknown };
const genome = makeGenomeV5((rawGenome.params ?? rawGenome) as never);

const opponentSpecs = process.argv.flatMap((value, index) =>
  value === '--opponent' && process.argv[index + 1] ? [process.argv[index + 1]!] : [],
);
if (opponentSpecs.length === 0) throw new Error('至少给一个 --opponent name=path（或 random/greedy）');
const opponents: OpponentSpec[] = opponentSpecs.map((spec) => {
  const [name, path] = spec.includes('=') ? spec.split('=', 2) : [spec, undefined];
  if (name === 'random') return { name: 'random', policy: new RandomLegalPolicy() };
  if (name === 'greedy') return { name: 'greedy', policy: new GreedyPolicy() };
  if (!path) throw new Error(`--opponent ${spec} 需要 name=path`);
  return { name: name!, policy: new HeuristicPolicyV3(loadV3(resolve(path))) };
});

const score = evaluateGenomeV5(genome, {
  games: pairs * 2 * opponents.length,
  seedBase: seedBase + pairStart,
  opponents,
  computeHashes: false,
});
const summary = { genomeId: genome.id, pairs, pairStart, seedBase, ...score };
if (out) {
  mkdirSync(dirname(out), { recursive: true });
  writeFileSync(out, `${JSON.stringify(summary, null, 2)}\n`);
}
console.log(JSON.stringify(summary));
