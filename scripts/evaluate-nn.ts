/**
 * T9.21 M2 棋力评估：NN 策略 vs Genome v3 / 基线，奇偶换座 + Wilson 95% CI。
 *
 * 用法：
 *   pnpm nn:strength -- --games 1000 --opponent champion --seed nn-strength \
 *     --weights data/nn/bc-model.json --out data/nn/eval-strength-champion.json
 */
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';

import { generateActionsV2 } from '../src/policy/candidates-v2.js';
import { GreedyPolicy } from '../src/policy/greedy.js';
import { HeuristicPolicy } from '../src/policy/heuristic.js';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import { RandomLegalPolicy } from '../src/policy/random.js';
import type { GenomeV3Params } from '../src/policy/schema3.js';
import type { SeasonsPolicy } from '../src/policy/types.js';
import { createNnModel, parseNnModelFile } from '../src/nn/model.js';
import { NnPolicy } from '../src/nn/policy.js';
import { ValueSearchPolicy } from '../src/policy/value-search.js';
import { ValueHead, parseValueHeadFile } from '../src/training/value-head.js';
import { evaluateStrength } from '../src/training/strength-eval.js';

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? String(process.argv[index + 1]) : fallback;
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

const weightsPath = arg('--weights', 'data/nn/bc-model.json');
const opponentName = arg('--opponent', 'champion');
const games = intArg('--games', 1000);
const seed = arg('--seed', 'nn-strength');
const maxSteps = intArg('--max-steps', 2000);
const candidatesMode = arg('--candidates', 'v2');
const draftInfo = !process.argv.includes('--no-draft-info');
const out = arg('--out', `data/nn/eval-strength-${opponentName}.json`);
const valueHeadPath = arg('--value-head', '');
const outGames = arg('--out-games', '');
const searchTopK = intArg('--search-topk', 4);
if (candidatesMode !== 'v1' && candidatesMode !== 'v2') {
  throw new Error('--candidates 只支持 v1 / v2');
}

const model = parseNnModelFile(JSON.parse(await readFile(weightsPath, 'utf8')) as unknown);
const nnModel = createNnModel(model.parameters);
const baseCandidate = new NnPolicy(nnModel);
const candidate: SeasonsPolicy = valueHeadPath
  ? new ValueSearchPolicy(
      baseCandidate,
      nnModel,
      new ValueHead(
        parseValueHeadFile(JSON.parse(await readFile(valueHeadPath, 'utf8')) as unknown),
      ),
      { topK: searchTopK },
    )
  : baseCandidate;
const opponent: SeasonsPolicy =
  opponentName === 'random'
    ? new RandomLegalPolicy()
    : opponentName === 'greedy'
      ? new GreedyPolicy()
      : opponentName === 'heuristic-v1'
        ? new HeuristicPolicy()
        : opponentName === 'champion'
          ? new HeuristicPolicyV3(await loadParams('data/evolve-v3/champion.json'))
          : new HeuristicPolicyV3(await loadParams(opponentName));

process.stderr.write(
  `[nn:strength] ${candidate.id} vs ${opponent.id} games=${games} seed=${seed} ` +
    `candidates=${candidatesMode} draftInfo=${draftInfo} weights=${weightsPath}\n`,
);

const lastProgress = { at: 0 };
const gameOutcomes: Array<{ index: number; outcome: string; detail: string }> = [];
const summary = evaluateStrength(candidate, opponent, {
  games,
  seed,
  maxSteps,
  ...(candidatesMode === 'v2' ? { candidateGenerator: generateActionsV2 } : {}),
  draftInfo,
  onGame(index, outcome, detail) {
    gameOutcomes.push({ index, outcome, detail });
    if (index === 0 || (index + 1) % 25 === 0 || index === games - 1) {
      const elapsed = (performance.now() - lastProgress.at) / 1000;
      lastProgress.at = performance.now();
      process.stderr.write(
        `[nn:strength] ${index + 1}/${games} ${outcome} ${detail} ` +
          `(game ${(elapsed).toFixed(1)}s pair-window)\n`,
      );
    }
  },
});

const report = {
  ...summary,
  weights: weightsPath,
  candidates: candidatesMode,
  draftInfo,
  ...(valueHeadPath ? { valueHead: valueHeadPath, searchTopK } : {}),
};
await mkdir(dirname(out), { recursive: true });
if (outGames) {
  await mkdir(dirname(outGames), { recursive: true });
  await writeFile(
    outGames,
    `${gameOutcomes.map((game) => JSON.stringify(game)).join('\n')}\n`,
  );
}
await writeFile(out, `${JSON.stringify(report, null, 2)}\n`);
process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
