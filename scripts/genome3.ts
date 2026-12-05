#!/usr/bin/env tsx
/**
 * 打印 / 导出 Genome v3 注册表。
 *
 *   pnpm genome3                  # 分组表 + 摘要
 *   pnpm genome3 --json           # 完整默认 genome JSON（stdout）
 *   pnpm genome3 --out data/genome3-default.json
 */
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import {
  CARD_IDS,
  CARD_POOL_HASH,
  GENE_COUNT,
  GENE_GROUP_SPECS,
  GENE_SPECS,
  MACRO_FEATURES,
  MACRO_GROUPS,
  MACRO_SIDES,
  SEASON_COUNT,
  canonicalGenomeV3Object,
  defaultGenomeV3Params,
  makeGenomeV3,
} from '../src/policy/schema3.js';

function arg(name: string): string | undefined {
  const index = process.argv.indexOf(`--${name}`);
  if (index < 0) return undefined;
  const value = process.argv[index + 1];
  if (!value || value.startsWith('--')) return undefined;
  return value;
}

function has(name: string): boolean {
  return process.argv.includes(`--${name}`);
}

const params = defaultGenomeV3Params();
const genome = makeGenomeV3(params);
const json = JSON.stringify(canonicalGenomeV3Object(params), null, 2);

const out = arg('out');
if (out) {
  const path = resolve(out);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `${json}\n`, 'utf8');
  process.stdout.write(`wrote ${path}\n`);
}

if (has('json')) {
  process.stdout.write(`${json}\n`);
  process.exit(0);
}

const sum = GENE_GROUP_SPECS.reduce((total, group) => total + group.count, 0);
if (sum !== GENE_COUNT) {
  process.stderr.write(`group count ${sum} != GENE_COUNT ${GENE_COUNT}\n`);
  process.exit(1);
}

const pad = (value: string | number, width: number): string => String(value).padEnd(width);
process.stdout.write(`Genome v3 registry\n`);
process.stdout.write(
  `schema=3 policy=heuristic-v3 players=2 cards=${CARD_IDS.length} seasons=${SEASON_COUNT} genes=${GENE_COUNT}\n`,
);
process.stdout.write(`cardPoolHash=${CARD_POOL_HASH}\n`);
process.stdout.write(`default id=${genome.id}\n\n`);

process.stdout.write(`${pad('group', 18)}${pad('count', 7)}${pad('p', 6)}${pad('sigma', 8)}label\n`);
for (const group of GENE_GROUP_SPECS) {
  process.stdout.write(
    `${pad(group.id, 18)}${pad(group.count, 7)}${pad(group.mutationProbability, 6)}${pad(
      group.mutationSigma,
      8,
    )}${group.label}\n`,
  );
}
process.stdout.write(`${pad('TOTAL', 18)}${pad(GENE_COUNT, 7)}\n\n`);

process.stdout.write('macro: 9 groups x 2 sides x 5 features\n');
process.stdout.write(`groups: ${MACRO_GROUPS.join(', ')}\n`);
process.stdout.write(`sides: ${MACRO_SIDES.join(', ')}\n`);
process.stdout.write(`features: ${MACRO_FEATURES.join(', ')}\n\n`);

const sampleKeys = [
  'weights.cardPoints',
  'actions.summonBase',
  'thresholds.saveEnergyMonth',
  'cardTime.1.0',
  'macro.summon_magic.opp.familiars',
  'pairSynergy.1.0',
  'pairCounter.222.out.3',
];
const byKey = new Map(GENE_SPECS.map((spec) => [spec.key, spec]));
process.stdout.write('sample genes:\n');
for (const key of sampleKeys) {
  const spec = byKey.get(key);
  if (!spec) {
    process.stderr.write(`missing gene spec ${key}\n`);
    process.exit(1);
  }
  process.stdout.write(
    `  ${pad(key, 38)} default=${pad(spec.defaultValue, 6)} range=[${spec.min}, ${spec.max}]\n`,
  );
}
