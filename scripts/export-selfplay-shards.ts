/**
 * NN self-play winner-imitation shards (T9.21).
 *
 * Usage:
 *   pnpm selfplay:shards -- --games 300 --seed selfplay-1 \
 *     --weights data/nn/bc-model.json --out data/nn/selfplay-shards
 *
 * Both seats play the NN policy (v2 candidates + visible draft knowledge).
 * Only the winning side's decisions become labels (`--all` keeps both sides
 * for an ablation). No Genome v3 labels are involved: the champion is only
 * used later as an evaluation baseline. Records reuse the `BcShardRecord`
 * contract so `bc:train` needs no changes.
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';

import { generateActionsV2 } from '../src/policy/candidates-v2.js';
import { DraftKnowledgeBook } from '../src/policy/draft-info.js';
import { runA2Game } from '../src/engine/a2.js';
import type { SeasonsPolicy } from '../src/policy/types.js';
import { BC_SHARD_VERSION, encodeBcShardRecord, shardFileName } from '../src/training/bc-shards.js';
import type { BcShardRecord } from '../src/training/bc-shards.js';
import type { BcSample, BcSplit } from '../src/training/bc-export.js';
import {
  buildSelfPlaySample,
  selectWinnerSamples,
  selfPlaySplit,
} from '../src/training/selfplay-export.js';
import { NN_ENCODER_VERSION } from '../src/nn/encoder.js';
import { nnCardTable } from '../src/nn/card-table.js';
import { parseNnModelFile } from '../src/nn/model.js';
import { createNnPolicyFromFile } from '../src/nn/policy.js';

function arg(name: string, fallback?: string): string | undefined {
  const index = process.argv.indexOf(`--${name}`);
  if (index >= 0) {
    const value = process.argv[index + 1];
    if (value !== undefined && !value.startsWith('--')) return value;
  }
  return fallback;
}

function intArg(name: string, fallback: number): number {
  const raw = arg(name);
  if (raw === undefined) return fallback;
  const value = Number(raw);
  if (!Number.isFinite(value) || !Number.isInteger(value) || value < 1) {
    throw new Error(`--${name} must be a positive integer: ${raw}`);
  }
  return value;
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

function writeShard(
  outDir: string,
  split: BcSplit,
  shard: OpenShard,
): { file: string; samples: number; matches: number } {
  const file = shardFileName(split, shard.index);
  const payload = shard.lines.join('');
  fs.writeFileSync(path.join(outDir, file), zlib.gzipSync(Buffer.from(payload, 'utf8')));
  return { file, samples: shard.samples, matches: shard.matches };
}

function flush(outDir: string, split: BcSplit, state: SplitState): void {
  if (!state.current || state.current.samples === 0) return;
  state.shards.push(writeShard(outDir, split, state.current));
  state.current = null;
}

/** Feed each seat only the draft knowledge visible from its own view. */
class DraftAwareSelfPlayPolicy implements SeasonsPolicy {
  readonly id: string;

  constructor(
    private readonly inner: SeasonsPolicy,
    private readonly books: Map<number, DraftKnowledgeBook>,
  ) {
    this.id = inner.id;
  }

  decide(view: Parameters<SeasonsPolicy['decide']>[0], candidates: Parameters<SeasonsPolicy['decide']>[1], ctx: Parameters<SeasonsPolicy['decide']>[2]) {
    let book = this.books.get(ctx.seat);
    if (!book) {
      book = new DraftKnowledgeBook();
      this.books.set(ctx.seat, book);
    }
    const draftInfo = book.observe(ctx.seat, view);
    return this.inner.decide(view, candidates, { ...ctx, draftInfo });
  }
}

async function main(): Promise<void> {
  const games = intArg('games', 300);
  const seed = arg('seed', 'selfplay-1')!;
  const outDir = path.resolve(arg('out', 'data/nn/selfplay-shards')!);
  const shardSize = intArg('shard-size', 2000);
  const valEvery = intArg('val-every', 5);
  const maxSteps = intArg('max-steps', 2000);
  const weightsPath = path.resolve(arg('weights', 'data/nn/bc-model.json')!);
  const keepAll = process.argv.includes('--all');

  const file = parseNnModelFile(JSON.parse(await fs.promises.readFile(weightsPath, 'utf8')) as unknown);
  const nn = createNnPolicyFromFile(file);
  const engineFingerprint = `selfplay:${nn.id}:${seed}`;

  fs.mkdirSync(outDir, { recursive: true });
  for (const name of fs.readdirSync(outDir)) {
    if (/^(train|val)-\d{5}\.jsonl\.gz$/.test(name) || name === 'manifest.json') {
      fs.rmSync(path.join(outDir, name));
    }
  }

  const states: Record<BcSplit, SplitState> = {
    train: { current: null, shards: [], samples: 0, matches: 0 },
    val: { current: null, shards: [], samples: 0, matches: 0 },
  };
  const startedAt = performance.now();
  let decisions = 0;
  let failures = 0;
  let draws = 0;
  let steps = 0;
  const winnerSeats: Record<string, number> = {};
  const sinceLog = { at: startedAt, decisionAt: 0 };

  for (let i = 0; i < games; i += 1) {
    const split = selfPlaySplit(i, valEvery);
    const matchId = `${seed}:game:${i}`;
    const books = new Map<number, DraftKnowledgeBook>();
    const policy = new DraftAwareSelfPlayPolicy(nn, books);
    const samples: BcSample[] = [];
    try {
      const result = runA2Game({
        seed: `${seed}:${i}`,
        policy,
        focusSeat: (i % 2) as 0 | 1,
        candidateGenerator: generateActionsV2,
        maxSteps,
        computeHashes: false,
        onDecision(trace) {
          let book = books.get(trace.actor);
          if (!book) {
            book = new DraftKnowledgeBook();
            books.set(trace.actor, book);
          }
          const draftInfo = book.observe(trace.actor, trace.view);
          const sample = buildSelfPlaySample(trace, draftInfo, { matchId, split, engineFingerprint });
          if (sample !== null) samples.push(sample);
        },
      });
      steps += result.steps;
      if (result.winner === null) {
        draws += 1;
        continue;
      }
      winnerSeats[String(result.winner)] = (winnerSeats[String(result.winner)] ?? 0) + 1;
      const kept = keepAll ? samples : selectWinnerSamples(samples, result.winner);
      const records: BcShardRecord[] = kept.map((sample) => encodeBcShardRecord(sample));
      decisions += records.length;
      const state = states[split];
      if (state.current && state.current.samples + records.length > shardSize) {
        flush(outDir, split, state);
      }
      if (records.length > 0) {
        if (!state.current) {
          state.current = { index: state.shards.length, lines: [], samples: 0, matches: 0 };
        }
        for (const record of records) state.current.lines.push(`${JSON.stringify(record)}\n`);
        state.current.samples += records.length;
        state.current.matches += 1;
        state.samples += records.length;
        state.matches += 1;
      }
    } catch (error) {
      failures += 1;
      process.stderr.write(
        `[selfplay:shards] game ${i} failed: ${error instanceof Error ? error.message : String(error)}\n`,
      );
    }

    const now = performance.now();
    if ((i + 1) % 10 === 0 || i + 1 === games || now - sinceLog.at > 30_000) {
      const secs = (now - sinceLog.at) / 1000;
      const gameSecs = (now - startedAt) / 1000 / (i + 1);
      process.stderr.write(
        `[selfplay:shards] ${i + 1}/${games} games, ${decisions} samples, ` +
          `${gameSecs.toFixed(2)}s/game, ${((decisions - sinceLog.decisionAt) / Math.max(secs, 0.001)).toFixed(1)} samples/s, ` +
          `failures=${failures} draws=${draws}\n`,
      );
      sinceLog.at = now;
      sinceLog.decisionAt = decisions;
    }
  }

  flush(outDir, 'train', states.train);
  flush(outDir, 'val', states.val);

  const manifest = {
    version: BC_SHARD_VERSION,
    encoderVersion: NN_ENCODER_VERSION,
    cardPoolHash: nnCardTable().cardPoolHash,
    shardSize,
    input: `selfplay:${nn.id}:${seed}${keepAll ? ':all' : ':winner'}`,
    weights: path.relative(process.cwd(), weightsPath),
    totals: {
      samples: states.train.samples + states.val.samples,
      matches: states.train.matches + states.val.matches,
    },
    splits: {
      train: { samples: states.train.samples, matches: states.train.matches, shards: states.train.shards },
      val: { samples: states.val.samples, matches: states.val.matches, shards: states.val.shards },
    },
  };
  await fs.promises.writeFile(path.join(outDir, 'manifest.json'), `${JSON.stringify(manifest, null, 2)}\n`);

  const summary = {
    games: games - failures,
    failures,
    draws,
    winnerSeats,
    decisions,
    avgSteps: steps / Math.max(games - failures, 1),
    seconds: (performance.now() - startedAt) / 1000,
    out: outDir,
    totals: manifest.totals,
  };
  process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
  if (failures > 0 && games - failures === 0) throw new Error('all self-play games failed');
}

await main();
