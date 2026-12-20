/**
 * Encode exported human BC samples into compact NN training shards (M2).
 *
 * Usage:
 *   pnpm nn:shards -- --input data/bc/human-samples.jsonl.gz --out data/nn/shards
 *   pnpm nn:shards -- --input data/bc/human-samples.jsonl.gz --limit 1000
 *
 * Reads `BcSample` JSONL from `src/training/bc-export.ts`, encodes every
 * sample with `encodeBcShardRecord` (`src/training/bc-shards.ts`) and writes
 * gzip JSONL shards `<split>-NNNNN.jsonl.gz` plus `manifest.json`. Matches
 * never cross shard boundaries; train and val are written to separate files.
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';

import { readBcSamples } from '../src/training/bc-eval.js';
import type { BcSplit } from '../src/training/bc-export.js';
import { encodeBcShardRecord, shardFileName } from '../src/training/bc-shards.js';
import { NN_ENCODER_VERSION } from '../src/nn/encoder.js';
import { nnCardTable } from '../src/nn/card-table.js';

function arg(name: string, fallback?: string): string | undefined {
  const index = process.argv.indexOf(`--${name}`);
  if (index >= 0) {
    const value = process.argv[index + 1];
    if (value !== undefined && !value.startsWith('--')) return value;
  }
  return fallback;
}

interface OpenShard {
  index: number;
  lines: string[];
  samples: number;
  matches: number;
}

interface SplitState {
  current: OpenShard | null;
  shards: Array<{ file: string; samples: number; matches: number }>;
  samples: number;
  matches: number;
}

function writeShard(outDir: string, split: BcSplit, shard: OpenShard): { file: string; samples: number; matches: number } {
  const file = shardFileName(split, shard.index);
  const payload = shard.lines.join('');
  const gz = zlib.gzipSync(Buffer.from(payload, 'utf8'));
  fs.writeFileSync(path.join(outDir, file), gz);
  return { file, samples: shard.samples, matches: shard.matches };
}

async function main(): Promise<void> {
  const input = path.resolve(arg('input', 'data/bc/human-samples.jsonl.gz')!);
  const outDir = path.resolve(arg('out', 'data/nn/shards')!);
  const shardSize = Number(arg('shard-size', '2000'));
  if (!Number.isFinite(shardSize) || shardSize < 1 || !Number.isInteger(shardSize)) {
    throw new Error(`--shard-size must be a positive integer: ${shardSize}`);
  }
  const limitArg = arg('limit');
  const limit = limitArg === undefined ? Infinity : Number(limitArg);
  if (limitArg !== undefined && (!Number.isFinite(limit) || limit <= 0)) {
    throw new Error(`--limit must be positive: ${limitArg}`);
  }

  fs.mkdirSync(outDir, { recursive: true });
  // Remove stale shard files from an earlier export; keep manifest overwritten at the end.
  for (const name of fs.readdirSync(outDir)) {
    if (/^(train|val)-\d{5}\.jsonl\.gz$/.test(name)) fs.rmSync(path.join(outDir, name));
  }

  const states: Record<BcSplit, SplitState> = {
    train: { current: null, shards: [], samples: 0, matches: 0 },
    val: { current: null, shards: [], samples: 0, matches: 0 },
  };
  const startedAt = performance.now();
  let processed = 0;
  let currentMatch: string | null = null;
  let currentSplit: BcSplit | null = null;
  let currentRecords: string[] = [];
  let currentSeq = Number.NEGATIVE_INFINITY;
  const finishedMatches = new Set<string>();

  const flushMatch = (matchId: string, split: BcSplit, records: string[]): void => {
    const state = states[split];
    if (state.current !== null && state.current.samples + records.length > shardSize) {
      state.shards.push(writeShard(outDir, split, state.current));
      state.current = null;
    }
    if (state.current === null) {
      state.current = { index: state.shards.length, lines: [], samples: 0, matches: 0 };
    }
    state.current.lines.push(...records);
    state.current.samples += records.length;
    state.current.matches += 1;
    state.samples += records.length;
    state.matches += 1;
    void matchId;
  };

  for await (const sample of readBcSamples(input)) {
    if (processed >= limit) break;
    const matchId = sample.metadata.matchId;
    if (currentMatch !== null && matchId !== currentMatch) {
      if (currentSplit === null) throw new Error('bc shard: missing split');
      flushMatch(currentMatch, currentSplit, currentRecords);
      finishedMatches.add(currentMatch);
      currentRecords = [];
      currentSeq = Number.NEGATIVE_INFINITY;
    }
    if (matchId !== currentMatch) {
      if (finishedMatches.has(matchId)) {
        throw new Error(`bc shard: match ${matchId} appears non-contiguously in input`);
      }
      currentMatch = matchId;
      currentSplit = sample.metadata.split;
    } else if (currentSplit !== sample.metadata.split) {
      throw new Error(`bc shard: split changed inside match ${matchId}`);
    }
    if (sample.metadata.seq <= currentSeq) {
      throw new Error(`bc shard: non-ascending seq in match ${matchId}`);
    }
    currentSeq = sample.metadata.seq;
    currentRecords.push(`${JSON.stringify(encodeBcShardRecord(sample))}\n`);
    processed += 1;
    if (processed % 2000 === 0) {
      process.stderr.write(`encoded ${processed} samples (${Math.round((performance.now() - startedAt) / 1000)}s)\n`);
    }
  }
  if (currentMatch !== null) {
    if (currentSplit === null) throw new Error('bc shard: missing split');
    flushMatch(currentMatch, currentSplit, currentRecords);
  }
  for (const split of ['train', 'val'] as const) {
    const state = states[split];
    if (state.current !== null) {
      state.shards.push(writeShard(outDir, split, state.current));
      state.current = null;
    }
  }

  const table = nnCardTable();
  const manifest = {
    version: 1,
    encoderVersion: NN_ENCODER_VERSION,
    cardPoolHash: table.cardPoolHash,
    shardSize,
    input,
    totals: {
      samples: states.train.samples + states.val.samples,
      matches: states.train.matches + states.val.matches,
    },
    splits: {
      train: { samples: states.train.samples, matches: states.train.matches, shards: states.train.shards },
      val: { samples: states.val.samples, matches: states.val.matches, shards: states.val.shards },
    },
  };
  fs.writeFileSync(path.join(outDir, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);
  console.log(
    JSON.stringify(
      {
        out: outDir,
        elapsedMs: Math.round(performance.now() - startedAt),
        ...manifest,
      },
      null,
      2,
    ),
  );
}

main().catch((error: unknown) => {
  console.error(error instanceof Error ? error.stack ?? error.message : String(error));
  process.exitCode = 1;
});
