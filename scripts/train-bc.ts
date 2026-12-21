/**
 * M2 behavior-cloning trainer in plain Node (no PyTorch).
 *
 * Usage:
 *   pnpm bc:train -- --shards data/nn/shards --out data/nn --epochs 12
 *
 * Reads the same JSONL.gz shard contract as `tools/nn/train_bc.py`, trains
 * `NnTrainer` (hand-written forward/backprop + AdamW) on masked cross-entropy
 * over candidate action scores, and writes `bc-model.json` (best val top1) +
 * `bc-model-report.json`. Unlike the Python trainer there is no `.pt`
 * checkpoint; the engine-readable JSON is the artifact.
 */
import { readFileSync } from 'node:fs';
import { mkdir, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { gunzipSync } from 'node:zlib';

import { nnCardTable } from '../src/nn/card-table.js';
import type { BcShardRecord } from '../src/training/bc-shards.js';
import {
  buildNnModelFile,
  createNnModel,
  parseNnModelFile,
  type NnModelWeights,
} from '../src/nn/model.js';
import { NnTrainer } from '../src/training/nn-trainer.js';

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

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle<T>(items: T[], random: () => number): void {
  for (let i = items.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    const swap = items[i]!;
    items[i] = items[j]!;
    items[j] = swap;
  }
}

interface Manifest {
  cardPoolHash: string;
  encoderVersion: number;
  splits: Record<'train' | 'val', { shards: { file: string; samples: number }[] }>;
}

interface LoadedShard {
  file: string;
  lines: string[];
}

function loadShard(shardsDir: string, file: string): LoadedShard {
  const text = gunzipSync(readFileSync(join(shardsDir, file))).toString('utf8');
  const lines = text.split('\n').filter((line) => line.trim().length > 0);
  return { file, lines };
}

function parseRecord(line: string): BcShardRecord {
  return JSON.parse(line) as BcShardRecord;
}

interface EvalMetrics {
  samples: number;
  correct: number;
  top1: number;
  byPhase: Record<string, { samples: number; correct: number }>;
}

function evaluate(
  weights: NnModelWeights,
  shardsDir: string,
  shards: { file: string }[],
  maxSamples: number,
): EvalMetrics {
  const model = createNnModel(weights);
  let samples = 0;
  let correct = 0;
  const byPhase: Record<string, { samples: number; correct: number }> = {};
  for (const shard of shards) {
    if (samples >= maxSamples) break;
    const text = gunzipSync(readFileSync(join(shardsDir, shard.file))).toString('utf8');
    for (const line of text.split('\n')) {
      if (samples >= maxSamples) break;
      if (line.trim().length === 0) continue;
      const record = parseRecord(line);
      const scores = model.forward({ state: record.state, actions: record.actions }).scores;
      let best = 0;
      for (let i = 1; i < scores.length; i += 1) if (scores[i]! > scores[best]!) best = i;
      const hit = best === record.humanIndex;
      const phase = record.phase;
      const bucket = (byPhase[phase] ??= { samples: 0, correct: 0 });
      bucket.samples += 1;
      if (hit) {
        bucket.correct += 1;
        correct += 1;
      }
      samples += 1;
    }
  }
  return {
    samples,
    correct,
    top1: samples === 0 ? 0 : correct / samples,
    byPhase,
  };
}

async function main(): Promise<void> {
  const shardsDir = resolve(arg('shards', 'data/nn/shards')!);
  const outDir = resolve(arg('out', 'data/nn')!);
  const epochs = numberArg('epochs', 12);
  const batchSize = numberArg('batch-size', 64);
  const lr = numberArg('lr', 3e-4);
  const weightDecay = numberArg('weight-decay', 1e-2);
  const seed = numberArg('seed', 1);
  const evalEvery = numberArg('eval-every', 1);
  const maxValBatches = numberArg('max-val-batches', 50);
  const limitTrain = numberArg('limit-train', 0);
  const limitVal = numberArg('limit-val', 0);
  const patience = numberArg('patience', 4);
  const initPath = arg('init');
  if (!Number.isInteger(batchSize) || batchSize <= 0) throw new Error('--batch-size 必须是正整数');

  const manifestText = readFileSync(join(shardsDir, 'manifest.json'), 'utf8');
  const manifest = JSON.parse(manifestText) as Manifest;
  const tableHash = nnCardTable().cardPoolHash;
  if (manifest.cardPoolHash !== tableHash) {
    throw new Error(
      `card table cardPoolHash ${tableHash} != shard manifest ${manifest.cardPoolHash}`,
    );
  }

  const trainShards = manifest.splits.train.shards;
  const valShards = manifest.splits.val.shards;
  const trainShardFiles = trainShards.map((shard) => shard.file);
  const valShardFiles = valShards.map((shard) => shard.file);

  await mkdir(outDir, { recursive: true });
  const weightsPath = join(outDir, 'bc-model.json');
  const reportPath = join(outDir, 'bc-model-report.json');

  const trainer = new NnTrainer(seed);
  let initSource: string | null = null;
  if (initPath) {
    const file = parseNnModelFile(JSON.parse(readFileSync(resolve(initPath), 'utf8')));
    trainer.loadWeights(file.parameters);
    initSource = resolve(initPath);
  }
  const random = mulberry32(seed);
  const history: Record<string, unknown>[] = [];
  const startedAt = performance.now();
  let bestTop1 = -1;
  let bestEpoch = -1;
  let staleEpochs = 0;
  let trainSeenTotal = 0;

  for (let epoch = 1; epoch <= epochs; epoch += 1) {
    const epochStarted = performance.now();
    const shardOrder = [...trainShardFiles];
    shuffle(shardOrder, random);
    const remaining = limitTrain > 0 ? limitTrain - trainSeenTotal : Infinity;
    if (remaining <= 0) break;

    let seen = 0;
    let batch: BcShardRecord[] = [];
    let batches = 0;
    let lossSum = 0;
    let stopped = false;

    const flushBatch = (): void => {
      if (batch.length === 0) return;
      trainer.zeroGrad();
      let batchLoss = 0;
      for (const record of batch) {
        batchLoss += trainer.lossAndGrad(
          { state: record.state, actions: record.actions },
          record.humanIndex,
          1 / batch.length,
        );
      }
      trainer.optimize(lr, weightDecay);
      lossSum += batchLoss / batch.length;
      batches += 1;
      batch = [];
    };

    for (const file of shardOrder) {
      if (stopped) break;
      const shard = loadShard(shardsDir, file);
      shuffle(shard.lines, random);
      for (const line of shard.lines) {
        if (limitTrain > 0 && trainSeenTotal >= limitTrain) {
          stopped = true;
          break;
        }
        const record = parseRecord(line);
        batch.push(record);
        seen += 1;
        trainSeenTotal += 1;
        if (batch.length >= batchSize) flushBatch();
      }
    }
    flushBatch();

    const entry: Record<string, unknown> = {
      epoch,
      trainLoss: batches === 0 ? 0 : lossSum / batches,
      trainSamples: seen,
      seconds: Math.round((performance.now() - epochStarted) / 10) / 100,
    };
    if (evalEvery > 0 && epoch % evalEvery === 0) {
      const maxSamples =
        limitVal > 0
          ? limitVal
          : maxValBatches > 0
            ? maxValBatches * batchSize
            : Number.MAX_SAFE_INTEGER;
      const weights = trainer.weights();
      const metrics = evaluate(weights, shardsDir, valShards.map((s) => ({ file: s.file })), maxSamples);
      entry['val'] = metrics;
      if (metrics.top1 > bestTop1) {
        bestTop1 = metrics.top1;
        bestEpoch = epoch;
        staleEpochs = 0;
        const file = buildNnModelFile(weights, {
          source: 'bc-ts',
          epoch,
          valTop1: metrics.top1,
          seed,
        });
        await writeFile(weightsPath, `${JSON.stringify(file)}\n`);
      } else {
        staleEpochs += 1;
      }
    }
    history.push(entry);
    console.log(JSON.stringify(entry));
    if (patience > 0 && staleEpochs >= patience && history.length >= 2) break;
  }

  const report = {
    shards: shardsDir,
    cardPoolHash: manifest.cardPoolHash,
    encoderVersion: manifest.encoderVersion,
    trainer: 'ts',
    trainSamples: trainSeenTotal,
    valSamples: limitVal > 0 ? limitVal : maxValBatches > 0 ? maxValBatches * batchSize : null,
    epochs,
    batchSize,
    lr,
    weightDecay,
    seed,
    init: initSource,
    bestEpoch,
    bestValTop1: bestTop1,
    seconds: Math.round((performance.now() - startedAt) / 10) / 100,
    history,
    artifacts: { weights: weightsPath },
  };
  await writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`);
  console.log(
    JSON.stringify({
      bestEpoch,
      bestValTop1: bestTop1,
      report: reportPath,
      weights: weightsPath,
    }),
  );
}

await main();
