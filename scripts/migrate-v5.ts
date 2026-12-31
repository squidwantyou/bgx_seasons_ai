/**
 * v3 → v5 热启动：把旧 EV 的静态部分折进 cards.value。
 *
 * 用法：
 *   pnpm migrate:v5 -- --from data/evolve-league-r5-champion.json \
 *     --out data/evolve-v5/start.json
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { genomeV5FromV3 } from '../src/policy/migrate-v5.js';
import type { GenomeV3Params } from '../src/policy/schema3.js';

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`);
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1]! : fallback;
}

const from = resolve(arg('from', 'data/evolve-league-r5-champion.json'));
const out = resolve(arg('out', 'data/evolve-v5/start.json'));
const raw = JSON.parse(readFileSync(from, 'utf8')) as { params?: GenomeV3Params };
const genome = genomeV5FromV3(raw.params ?? (raw as unknown as GenomeV3Params));
mkdirSync(dirname(out), { recursive: true });
writeFileSync(
  out,
  `${JSON.stringify({ id: genome.id, note: `v5 warm start from ${from}`, params: genome.params }, null, 2)}\n`,
);
console.log(`wrote ${out} id=${genome.id}`);
