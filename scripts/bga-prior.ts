/**
 * Build candidate v3 genomes by adding the BGA human draft prior to base.cards[].draft.
 * Usage: tsx --tsconfig tsconfig.runtime.json scripts/bga-prior.ts \
 *   --champion data/evolve-v3/champion.json --model data/bga/draft-model.json \
 *   --out-dir data/bga --scales 2,4,6,8
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { makeGenomeV3 } from '../src/policy/schema3.js';

function arg(name: string, fallback: string): string {
  const i = process.argv.indexOf(name);
  return i >= 0 && process.argv[i + 1] ? String(process.argv[i + 1]) : fallback;
}

const championPath = arg('--champion', 'data/evolve-v3/champion.json');
const modelPath = arg('--model', 'data/bga/draft-model.json');
const outDir = arg('--out-dir', 'data/bga');
const prefix = arg('--prefix', 'genome-human');
const scales = arg('--scales', '2,4,6,8')
  .split(',')
  .map((x) => Number(x))
  .filter((x) => Number.isFinite(x) && x !== 0);

const champion = JSON.parse(readFileSync(championPath, 'utf8')) as {
  schema: number;
  game: string;
  players: number;
  policy: string;
  params: unknown;
};
const model = JSON.parse(readFileSync(modelPath, 'utf8')) as { values: Record<string, number> };
mkdirSync(outDir, { recursive: true });

const maxAbs = Math.max(...Object.values(model.values).map((x) => Math.abs(x)), 1e-6);

for (const scale of scales) {
  const params = structuredClone(champion.params) as {
    base: { cards: Record<string, { value?: number; draft?: number; activation?: number }> };
  };
  for (const [id, human] of Object.entries(model.values)) {
    const card = (params.base.cards[id] ??= {});
    card.draft = Math.max(-8, Math.min(8, Number(((card.draft ?? 0) + (scale * human) / maxAbs).toFixed(6))));
  }
  const genome = makeGenomeV3(params);
  const out = {
    schema: 3,
    game: 'seasons',
    players: 2,
    policy: 'heuristic-v3',
    id: genome.id,
    params: genome.params,
    source: { champion: championPath, model: modelPath, priorScale: scale },
  };
  const path = join(outDir, `${prefix}-${scale}.json`);
  writeFileSync(path, `${JSON.stringify(out, null, 2)}\n`);
  process.stdout.write(`${path} id=${genome.id}\n`);
}
