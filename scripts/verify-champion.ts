/**
 * 验证 champion genome：在指定 seed 段跑对 random+greedy 的 1000 局。
 *
 * 用法：pnpm verify:champion --champion data/evolve-v3/champion.json --games 1000 --seed-base 200000
 */
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { evaluateGenomeV3 } from '../src/evo/evaluate.js';
import { makeGenomeV3 } from '../src/policy/schema3.js';

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? String(process.argv[index + 1]) : fallback;
}

const championPath = arg('--champion', 'data/evolve-v3/champion.json');
const games = Number(arg('--games', '1000'));
const seedBase = Number(arg('--seed-base', '200000'));
const out = arg('--out', 'data/evolve-v3/verify.json');
if (!Number.isInteger(games) || games < 2 || games % 2 !== 0) throw new Error('--games 必须是正偶数');
if (!Number.isInteger(seedBase) || seedBase < 1) throw new Error('--seed-base 必须是正整数');

const champion = JSON.parse(await readFile(championPath, 'utf8')) as { id?: string; params: unknown };
const genome = makeGenomeV3(champion.params);
const score = evaluateGenomeV3(genome, { games, seedBase, computeHashes: false, maxSteps: 1000 });
const summary = { champion: champion.id ?? genome.id, seedBase, ...score };
await mkdir(dirname(out), { recursive: true });
await writeFile(out, `${JSON.stringify(summary, null, 2)}\n`);
process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
