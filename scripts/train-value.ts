/**
 * Train a standalone state-value head on frozen BC features + finished match results.
 *
 * Usage:
 *   pnpm value:train -- --shards data/nn/shards --model data/nn/bc-model.json \
 *     --out data/nn/value-head.json --db /var/lib/bgx/bgx.db
 *
 * The value head predicts final margin from the 128-d pooled state of the BC
 * model. It is only used by one-ply search; training never changes the BC model.
 */
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, join, resolve } from 'node:path';
import { gunzipSync } from 'node:zlib';

import { createNnModel, parseNnModelFile } from '../src/nn/model.js';
import type { BcShardRecord } from '../src/training/bc-shards.js';
import {
  fitValueHead,
  valueTargetForScores,
  type ValueHeadSample,
} from '../src/training/value-head.js';
import { loadFinishedOutcomes } from '../src/training/outcomes.js';
import { createSqliteRunner } from '../src/training/replay-db.js';

function arg(name: string, fallback?: string): string | undefined {
  const index = process.argv.indexOf(`--${name}`);
  if (index >= 0) {
    const value = process.argv[index + 1];
    if (value !== undefined && !value.startsWith('--')) return value;
  }
  return fallback;
}

function numberArg(name: string, fallback: number): number {
  const raw = arg(name);
  if (raw === undefined) return fallback;
  const value = Number(raw);
  if (!Number.isFinite(value)) throw new Error(`--${name} 必须是数字：${raw}`);
  return value;
}

function integerArg(name: string, fallback: number): number {
  const value = numberArg(name, fallback);
  if (!Number.isInteger(value)) throw new Error(`--${name} 必须是整数：${value}`);
  return value;
}

const shardsDir = resolve(arg('shards', 'data/nn/shards')!);
const modelPath = resolve(arg('model', 'data/nn/bc-model.json')!);
const outPath = resolve(arg('out', 'data/nn/value-head.json')!);
const dbPath = arg('db', '/var/lib/bgx/bgx.db')!;
const noSudo = process.argv.includes('--no-sudo');
const epochs = integerArg('epochs', 12);
const hiddenDim = integerArg('hidden', 64);
const batchSize = integerArg('batch', 256);
const learningRate = numberArg('lr', 0.001);
const weightDecay = numberArg('wd', 0);
const seed = integerArg('seed', 1);
const maxTrain = integerArg('max-train', 0);
const maxVal = integerArg('max-val', 0);

const modelFile = parseNnModelFile(JSON.parse(readFileSync(modelPath, 'utf8')) as unknown);
const model = createNnModel(modelFile.parameters);

const outcomes = loadFinishedOutcomes(createSqliteRunner(dbPath, { sudo: !noSudo }));

const shardFiles = readdirSync(shardsDir)
  .filter((file) => /^(train|val)-\d+\.jsonl\.gz$/.test(file))
  .sort();
if (shardFiles.length === 0) throw new Error(`没有找到 shard：${shardsDir}`);

const trainSamples: ValueHeadSample[] = [];
const valSamples: ValueHeadSample[] = [];
const seenTrainMatches = new Set<string>();
const seenValMatches = new Set<string>();
let records = 0;
let missingOutcome = 0;
let invalidOutcome = 0;
let skippedMax = 0;

for (const file of shardFiles) {
  const text = gunzipSync(readFileSync(join(shardsDir, file))).toString('utf8');
  for (const line of text.split('\n')) {
    const trimmed = line.trim();
    if (trimmed.length === 0) continue;
    records += 1;
    const record = JSON.parse(trimmed) as BcShardRecord;
    const outcome = outcomes.get(record.matchId);
    if (!outcome) {
      missingOutcome += 1;
      continue;
    }
    let target: number;
    try {
      target = valueTargetForScores(outcome.scores, record.seat);
    } catch {
      invalidOutcome += 1;
      continue;
    }
    const isTrain = record.split === 'train';
    if (isTrain && maxTrain > 0 && trainSamples.length >= maxTrain) {
      skippedMax += 1;
      continue;
    }
    if (!isTrain && maxVal > 0 && valSamples.length >= maxVal) {
      skippedMax += 1;
      continue;
    }
    const state = model.forward({ state: record.state, actions: [] }).state;
    const sample: ValueHeadSample = { features: state, target };
    if (isTrain) {
      trainSamples.push(sample);
      seenTrainMatches.add(record.matchId);
    } else {
      valSamples.push(sample);
      seenValMatches.add(record.matchId);
    }
  }
  console.log(`loaded ${basename(file)}: train=${trainSamples.length} val=${valSamples.length}`);
}

if (trainSamples.length === 0 || valSamples.length === 0) {
  throw new Error(`样本不足：train=${trainSamples.length} val=${valSamples.length}`);
}

console.log(
  `training value head: input=${trainSamples[0]!.features.length} hidden=${hiddenDim} epochs=${epochs} ` +
    `samples train=${trainSamples.length} (${seenTrainMatches.size} matches) ` +
    `val=${valSamples.length} (${seenValMatches.size} matches); missingOutcome=${missingOutcome} invalidOutcome=${invalidOutcome} skipped=${skippedMax}`,
);

const fit = fitValueHead(trainSamples, valSamples, {
  hiddenDim,
  epochs,
  batchSize,
  learningRate,
  weightDecay,
  seed,
});

const report = {
  version: 1,
  createdAt: new Date().toISOString(),
  model: modelPath,
  shards: shardsDir,
  db: dbPath,
  records,
  used: { train: trainSamples.length, val: valSamples.length },
  missingOutcome,
  invalidOutcome,
  skippedMax,
  bestEpoch: fit.bestEpoch,
  train: fit.train,
  val: fit.val,
  history: fit.history,
};

const saved = {
  ...fit.head.toFile(),
  training: {
    sourceModel: modelPath,
    sourceShards: shardsDir,
    createdAt: report.createdAt,
    epochs,
    hiddenDim,
    samples: { train: trainSamples.length, val: valSamples.length },
    bestEpoch: fit.bestEpoch,
    train: fit.train,
    val: fit.val,
  },
};
mkdirSync(resolve(outPath, '..'), { recursive: true });
writeFileSync(outPath, `${JSON.stringify(saved, null, 2)}\n`);
writeFileSync(outPath.replace(/\.json$/, '.report.json'), `${JSON.stringify(report, null, 2)}\n`);
console.log(
  `value head saved: ${outPath}\n` +
    `train rmse=${fit.train.rmse.toFixed(4)} corr=${fit.train.corr.toFixed(4)} | ` +
    `val rmse=${fit.val.rmse.toFixed(4)} corr=${fit.val.corr.toFixed(4)} bestEpoch=${fit.bestEpoch}`,
);
