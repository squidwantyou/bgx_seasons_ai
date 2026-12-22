/**
 * Generate on-policy value data from NN-vs-champion games and train a value head.
 *
 * The human BC shards label human decisions; a search against the champion needs
 * values on the same matchup distribution. We record the BC model's 128-d state
 * features at every decision (both seats) and attach each game's final margin.
 * Labels use the seat that made the decision, so the head can be negated for the
 * opponent in one-ply search.
 *
 * Usage:
 *   pnpm value:matchup -- --games 200 --out data/nn/value-head-matchup.json
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';

import { runA2Game } from '../src/engine/a2.js';
import { createNnModel, parseNnModelFile } from '../src/nn/model.js';
import { NnPolicy } from '../src/nn/policy.js';
import { encodeState } from '../src/nn/encoder.js';
import { generateActionsV2 } from '../src/policy/candidates-v2.js';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import { defaultParams } from '../src/policy/params.js';
import {
  fitValueHead,
  valueTargetForScores,
  type ValueHeadSample,
  type ValueHeadTrainHistory,
} from '../src/training/value-head.js';

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? String(process.argv[index + 1]) : fallback;
}

function intArg(name: string, fallback: number): number {
  const value = Number(arg(name, String(fallback)));
  if (!Number.isInteger(value) || value < 1) throw new Error(`--${name} 必须是正整数`);
  return value;
}

const games = intArg('games', 150);
const weightsPath = resolve(arg('weights', 'data/nn/bc-model.json'));
const outPath = resolve(arg('out', 'data/nn/value-head-matchup.json'));
const seed = arg('seed', 'value-matchup');
const epochs = intArg('epochs', 12);
const hiddenDim = intArg('hidden', 64);

const model = createNnModel(
  parseNnModelFile(JSON.parse(readFileSync(weightsPath, 'utf8')) as unknown).parameters,
);
const nn = new NnPolicy(model);
const championRaw = JSON.parse(
  readFileSync('data/evolve-v3/champion.json', 'utf8'),
) as { params?: unknown };
if (!championRaw.params) throw new Error('champion.json 缺少 params');
const champion = new HeuristicPolicyV3(championRaw.params as never);

type Pending = { features: number[]; seat: number };
const trainSamples: ValueHeadSample[] = [];
const valSamples: ValueHeadSample[] = [];
let wins = 0;
let losses = 0;
let draws = 0;
let failures = 0;
let trainGames = 0;
let valGames = 0;

for (let i = 0; i < games; i += 1) {
  const focusSeat = (i % 2) as 0 | 1;
  const pending: Pending[] = [];
  try {
    const result = runA2Game({
      seed: `${seed}:${i}`,
      policy: nn,
      opponent: champion,
      focusSeat,
      candidateGenerator: generateActionsV2,
      computeHashes: false,
      maxSteps: 2000,
      onDecision(trace) {
        const encoded = encodeState(trace.view, trace.actor);
        const features = model.forward({ state: encoded, actions: [] }).state;
        pending.push({ features, seat: trace.actor });
      },
    });
    if (result.winner === focusSeat) wins += 1;
    else if (result.winner === null) draws += 1;
    else losses += 1;

    const scores = new Map<number, number>();
    result.scores.forEach((score, seat) => scores.set(seat, score));
    const isVal = i % 5 === 4;
    if (isVal) valGames += 1;
    else trainGames += 1;
    for (const item of pending) {
      const target = valueTargetForScores(scores, item.seat);
      (isVal ? valSamples : trainSamples).push({ features: item.features, target });
    }
  } catch (error) {
    failures += 1;
    if (i < 3 || i % 25 === 24) {
      console.error(`game ${i + 1} failed: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
  if ((i + 1) % 10 === 0) {
    console.error(
      `[value:matchup] ${i + 1}/${games} games; W/L/D=${wins}/${losses}/${draws} fail=${failures} ` +
        `train=${trainSamples.length} val=${valSamples.length}`,
    );
  }
}

if (trainSamples.length === 0 || valSamples.length === 0) {
  throw new Error(`样本不足：train=${trainSamples.length} val=${valSamples.length}`);
}

const fit = fitValueHead(trainSamples, valSamples, {
  hiddenDim,
  epochs,
  batchSize: 256,
  learningRate: 0.001,
  seed: 1,
});

const report = {
  version: 1,
  createdAt: new Date().toISOString(),
  games,
  wins,
  losses,
  draws,
  failures,
  trainGames,
  valGames,
  seed,
  weights: weightsPath,
  train: fit.train,
  val: fit.val,
  bestEpoch: fit.bestEpoch,
  history: fit.history as ValueHeadTrainHistory[],
};
const saved = {
  ...fit.head.toFile(),
  training: {
    source: 'matchup',
    matchup: 'bc-model vs champion',
    games,
    seed,
    train: fit.train,
    val: fit.val,
    bestEpoch: fit.bestEpoch,
  },
};
mkdirSync(resolve(outPath, '..'), { recursive: true });
writeFileSync(outPath, `${JSON.stringify(saved, null, 2)}\n`);
writeFileSync(outPath.replace(/\.json$/, '.report.json'), `${JSON.stringify(report, null, 2)}\n`);
console.log(
  `saved ${outPath}; games ${games} W/L/D=${wins}/${losses}/${draws} fail=${failures}\n` +
    `train rmse=${fit.train.rmse.toFixed(4)} corr=${fit.train.corr.toFixed(4)} | ` +
    `val rmse=${fit.val.rmse.toFixed(4)} corr=${fit.val.corr.toFixed(4)} bestEpoch=${fit.bestEpoch}`,
);
