/**
 * Offline BC evaluation on exported human samples.
 *
 * Usage:
 *   pnpm bc:eval -- --split val --policy heuristic-v1
 *   pnpm bc:eval -- --split val --policy heuristic-v3 --genome data/evolve-v3/champion.json
 *   pnpm bc:eval -- --split val --policy random
 *   pnpm bc:eval -- --split val --policy nn --weights data/nn/bc-model.json
 *
 * Reads `data/bc/human-samples.jsonl.gz` (or `--input <path>`), scores every
 * decision with the chosen policy, and reports top-1 agreement with the human
 * action overall and per phase / playerCount / matchKind / split. Evaluation
 * only sees `view + draftInfo + candidates`; it never touches engine state.
 */
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';

import { evaluateBcFile, type BcEvalSummary } from '../src/training/bc-eval.js';
import type { BcSplit } from '../src/training/bc-export.js';
import { GreedyPolicy } from '../src/policy/greedy.js';
import { HeuristicPolicy } from '../src/policy/heuristic.js';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import { RandomLegalPolicy } from '../src/policy/random.js';
import type { GenomeV3Params } from '../src/policy/schema3.js';
import type { SeasonsPolicy } from '../src/policy/types.js';
import { parseNnModelFile } from '../src/nn/model.js';
import { createNnPolicyFromFile } from '../src/nn/policy.js';

const POLICY_NAMES = ['heuristic-v1', 'heuristic-v3', 'random', 'greedy', 'nn'] as const;
type PolicyName = (typeof POLICY_NAMES)[number];

function arg(name: string, fallback?: string): string | undefined {
  const index = process.argv.indexOf(`--${name}`);
  if (index >= 0) {
    const value = process.argv[index + 1];
    if (value !== undefined && !value.startsWith('--')) return value;
  }
  return fallback;
}

function parseSplit(value: string | undefined): BcSplit | 'all' {
  if (value === undefined || value === 'all') return 'all';
  if (value === 'train' || value === 'val') return value;
  throw new Error(`--split 只能是 train / val / all：${value}`);
}

async function loadGenome(path: string): Promise<GenomeV3Params> {
  const raw = JSON.parse(await readFile(path, 'utf8')) as { params?: GenomeV3Params };
  if (!raw.params) throw new Error(`${path} 没有 params`);
  return raw.params;
}

async function createPolicy(
  name: PolicyName,
  genomePath: string,
  weightsPath: string,
): Promise<SeasonsPolicy> {
  switch (name) {
    case 'heuristic-v1':
      return new HeuristicPolicy();
    case 'heuristic-v3':
      return new HeuristicPolicyV3(await loadGenome(genomePath));
    case 'random':
      return new RandomLegalPolicy();
    case 'greedy':
      return new GreedyPolicy();
    case 'nn': {
      const raw = JSON.parse(await readFile(weightsPath, 'utf8')) as unknown;
      return createNnPolicyFromFile(parseNnModelFile(raw));
    }
  }
}

async function main(): Promise<void> {
  const policyName = (arg('policy', 'heuristic-v1') ?? 'heuristic-v1') as PolicyName;
  if (!POLICY_NAMES.includes(policyName)) {
    throw new Error(`--policy 只能是 ${POLICY_NAMES.join(' / ')}：${policyName}`);
  }
  const input = resolve(arg('input', 'data/bc/human-samples.jsonl.gz')!);
  const split = parseSplit(arg('split', 'val'));
  const seedPrefix = arg('seed', 'bc-eval')!;
  const genomePath = resolve(arg('genome', 'data/evolve-v3/champion.json')!);
  const weightsPath = resolve(arg('weights', 'data/nn/bc-model.json')!);
  const limitArg = arg('limit');
  const limit = limitArg === undefined ? Infinity : Number(limitArg);
  if (limitArg !== undefined && (!Number.isFinite(limit) || limit <= 0)) {
    throw new Error(`--limit 必须是正数：${limitArg}`);
  }
  const out = arg('out');

  const policy = await createPolicy(policyName, genomePath, weightsPath);
  const startedAt = performance.now();
  const summary: BcEvalSummary = await evaluateBcFile(input, policy, {
    split,
    seedPrefix,
    limit,
    onProgress: (evaluated) => {
      if (evaluated % 1000 === 0) process.stderr.write(`evaluated ${evaluated}\n`);
    },
  });
  const report = {
    policy: policy.id,
    input,
    split,
    seed: seedPrefix,
    ...(policyName === 'heuristic-v3' ? { genome: genomePath } : {}),
    ...(policyName === 'nn' ? { weights: weightsPath } : {}),
    elapsedMs: Math.round(performance.now() - startedAt),
    ...summary,
  };
  if (out !== undefined) {
    const outPath = resolve(out);
    await mkdir(dirname(outPath), { recursive: true });
    await writeFile(outPath, `${JSON.stringify(report, null, 2)}\n`);
    process.stderr.write(`report: ${outPath}\n`);
  }
  console.log(JSON.stringify(report, null, 2));
}

await main();
