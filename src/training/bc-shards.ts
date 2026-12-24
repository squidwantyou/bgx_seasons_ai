/**
 * M2 BC shard export: turn exported human BC samples into encoded training
 * records (`state` + encoded candidates + labels) that the Python trainer can
 * load without touching the engine or the raw view.
 *
 * A shard record is the stable cross-language contract between
 * `scripts/export-nn-shards.ts` (TS) and `tools/nn/dataset.py` (Python):
 *
 *   { version, encoderVersion, cardPoolHash, phase, matchId, seat, seq,
 *     split, playerCount, matchKind, humanIndex, state, actions,
 *     labelReward? }
 *
 * `state` is `NnEncodedState` and `actions` is `NnEncodedAction[]` from
 * `src/nn/encoder.ts`, so both sides feed the same tensors into the model.
 * Records keep input order; shard files never split a match.
 */
import type { BcSample, BcSplit } from './bc-export.js';
import type { NnEncodedAction, NnEncodedState } from '../nn/encoder.js';
import { encodeSample } from '../nn/encoder.js';
import { NN_ENCODER_VERSION } from '../nn/encoder.js';
import { nnCardTable } from '../nn/card-table.js';

export const BC_SHARD_VERSION = 1 as const;

export interface BcShardRecord {
  readonly version: typeof BC_SHARD_VERSION;
  readonly encoderVersion: number;
  readonly cardPoolHash: string;
  readonly phase: BcSample['phase'];
  readonly matchId: string;
  readonly seat: number;
  readonly seq: number;
  readonly split: BcSplit;
  readonly playerCount: number;
  readonly matchKind: BcSample['matchKind'];
  readonly humanIndex: number;
  readonly state: NnEncodedState;
  readonly actions: NnEncodedAction[];
  /**
   * 自对弈样本的终局分差（行动者座位视角：自己终局分 − 其余座位平均分）。
   * 人类/教师 BC 样本不带该字段；训练器据此做优势加权（AWR）。
   */
  readonly labelReward?: number;
}

export interface BcShardRecordExtras {
  /** 自对弈样本的终局分差（行动者座位视角）；不传则写普通 BC 记录。 */
  readonly labelReward?: number;
}

/** Encode one exported BC sample into a training record. */
export function encodeBcShardRecord(sample: BcSample, extras: BcShardRecordExtras = {}): BcShardRecord {
  if (!Number.isInteger(sample.humanIndex) || sample.humanIndex < 0 || sample.humanIndex >= sample.candidates.length) {
    throw new Error(`bc shard: invalid humanIndex ${sample.humanIndex} for ${sample.candidates.length} candidates`);
  }
  const encoded = encodeSample({
    view: sample.view,
    seat: sample.metadata.seat,
    candidates: sample.candidates.map((action) => ({ action })),
    draftInfo: sample.draftInfo,
  });
  return {
    version: BC_SHARD_VERSION,
    encoderVersion: NN_ENCODER_VERSION,
    cardPoolHash: nnCardTable().cardPoolHash,
    phase: sample.phase,
    matchId: sample.metadata.matchId,
    seat: sample.metadata.seat,
    seq: sample.metadata.seq,
    split: sample.metadata.split,
    playerCount: sample.metadata.playerCount,
    matchKind: sample.matchKind,
    humanIndex: sample.humanIndex,
    state: encoded.state,
    actions: encoded.actions,
    ...(extras.labelReward !== undefined ? { labelReward: extras.labelReward } : {}),
  };
}

/** Deterministic shard file name (`train-00000.jsonl.gz`). */
export function shardFileName(split: BcSplit, index: number): string {
  return `${split}-${String(index).padStart(5, '0')}.jsonl.gz`;
}

export interface BcShardSplitSummary {
  readonly samples: number;
  readonly matches: number;
  readonly shards: ReadonlyArray<{ readonly file: string; readonly samples: number; readonly matches: number }>;
}

export interface BcShardManifest {
  readonly version: typeof BC_SHARD_VERSION;
  readonly encoderVersion: number;
  readonly cardPoolHash: string;
  readonly shardSize: number;
  readonly input: string;
  readonly totals: { readonly samples: number; readonly matches: number };
  readonly splits: Readonly<Record<BcSplit, BcShardSplitSummary>>;
}
