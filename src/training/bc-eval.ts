/**
 * Offline BC evaluation: run a policy over exported human samples and measure
 * top-1 agreement with the human action (held-out matches only, determined by
 * the sample's deterministic `split`).
 *
 * The evaluation only reads `view + fairDraftInfo + candidates` from a sample;
 * it never touches engine state or hidden information, so the same code can
 * score any `SeasonsPolicy` (heuristic-v1/v3, random, or a future NN).
 */
import { createReadStream } from 'node:fs';
import { createInterface } from 'node:readline';
import { createGunzip } from 'node:zlib';

import { createRng } from '../rng.js';
import { defaultParams, type SeasonsParams } from '../policy/params.js';
import type { PolicyDecision, SeasonsPolicy } from '../policy/types.js';
import type { BcSample, BcSplit } from './bc-export.js';

export interface BcEvalOptions {
  /** Restrict to one split (`val` by default in the CLI); `all` keeps every match. */
  readonly split?: BcSplit | 'all';
  /** Prefix used to derive each sample's deterministic tie-break seed. */
  readonly seedPrefix?: string;
  /** Stop after this many *evaluated* samples (after split filtering). */
  readonly limit?: number;
  readonly params?: SeasonsParams;
  readonly onProgress?: (evaluated: number) => void;
}

export interface BcEvalBucket {
  readonly samples: number;
  readonly matched: number;
  readonly errors: number;
  readonly top1: number;
}

export interface BcEvalSummary {
  readonly samples: number;
  readonly matched: number;
  readonly errors: number;
  readonly top1: number;
  readonly byPhase: Readonly<Record<string, BcEvalBucket>>;
  readonly byPlayerCount: Readonly<Record<string, BcEvalBucket>>;
  readonly byMatchKind: Readonly<Record<string, BcEvalBucket>>;
  readonly bySplit: Readonly<Record<string, BcEvalBucket>>;
}

export interface BcSampleScore {
  readonly chosenIndex: number;
  readonly matched: boolean;
  /** True when the policy threw or returned an out-of-range candidate index. */
  readonly error: boolean;
}

interface Counters {
  samples: number;
  matched: number;
  errors: number;
}

class BucketMap {
  private readonly map = new Map<string, Counters>();

  add(key: string, matched: boolean, error: boolean): void {
    let counters = this.map.get(key);
    if (!counters) {
      counters = { samples: 0, matched: 0, errors: 0 };
      this.map.set(key, counters);
    }
    counters.samples += 1;
    if (matched) counters.matched += 1;
    if (error) counters.errors += 1;
  }

  toRecord(): Readonly<Record<string, BcEvalBucket>> {
    const record: Record<string, BcEvalBucket> = {};
    for (const key of [...this.map.keys()].sort()) {
      const counters = this.map.get(key)!;
      record[key] = toBucket(counters);
    }
    return record;
  }
}

function toBucket(counters: Counters): BcEvalBucket {
  return {
    samples: counters.samples,
    matched: counters.matched,
    errors: counters.errors,
    top1: counters.samples === 0 ? 0 : counters.matched / counters.samples,
  };
}

/**
 * Evaluate one sample with the given policy. A policy error (for example a
 * candidate set it cannot score) is reported as a miss rather than aborting
 * the whole run, so one bad sample cannot hide the rest of the baseline.
 */
export function scoreBcSample(
  sample: BcSample,
  policy: SeasonsPolicy,
  options: { readonly seedPrefix?: string; readonly params?: SeasonsParams } = {},
): BcSampleScore {
  const seedPrefix = options.seedPrefix ?? 'bc-eval';
  const seed = `${seedPrefix}:${sample.metadata.matchId}:${sample.metadata.seq}`;
  let decision: PolicyDecision;
  try {
    decision = policy.decide(sample.view, sample.candidates, {
      seat: sample.metadata.seat,
      rng: createRng(seed),
      params: options.params ?? defaultParams(),
      policyId: policy.id,
      draftInfo: sample.draftInfo,
    });
  } catch {
    return { chosenIndex: -1, matched: false, error: true };
  }
  const inRange =
    Number.isInteger(decision.candidateIndex) &&
    decision.candidateIndex >= 0 &&
    decision.candidateIndex < sample.candidates.length;
  if (!inRange) return { chosenIndex: decision.candidateIndex, matched: false, error: true };
  return {
    chosenIndex: decision.candidateIndex,
    matched: decision.candidateIndex === sample.humanIndex,
    error: false,
  };
}

/** Accumulates BC top-1 rates overall and per phase/playerCount/matchKind/split. */
export class BcEvalCollector {
  private readonly total: Counters = { samples: 0, matched: 0, errors: 0 };
  private readonly byPhase = new BucketMap();
  private readonly byPlayerCount = new BucketMap();
  private readonly byMatchKind = new BucketMap();
  private readonly bySplit = new BucketMap();

  add(sample: BcSample, matched: boolean, error: boolean): void {
    this.total.samples += 1;
    if (matched) this.total.matched += 1;
    if (error) this.total.errors += 1;
    const metadata = sample.metadata;
    this.byPhase.add(String(sample.phase), matched, error);
    this.byPlayerCount.add(String(metadata?.playerCount ?? 'unknown'), matched, error);
    this.byMatchKind.add(sample.matchKind, matched, error);
    this.bySplit.add(String(metadata?.split ?? 'unknown'), matched, error);
  }

  summary(): BcEvalSummary {
    const overall = toBucket(this.total);
    return {
      samples: overall.samples,
      matched: overall.matched,
      errors: overall.errors,
      top1: overall.top1,
      byPhase: this.byPhase.toRecord(),
      byPlayerCount: this.byPlayerCount.toRecord(),
      byMatchKind: this.byMatchKind.toRecord(),
      bySplit: this.bySplit.toRecord(),
    };
  }
}

/** Stream `BcSample` JSONL (optionally gzip) and evaluate it in memory-light fashion. */
export async function evaluateBcFile(
  file: string,
  policy: SeasonsPolicy,
  options: BcEvalOptions = {},
): Promise<BcEvalSummary> {
  const split = options.split ?? 'all';
  const limit = options.limit ?? Number.POSITIVE_INFINITY;
  const collector = new BcEvalCollector();
  let evaluated = 0;
  for await (const sample of readBcSamples(file)) {
    if (split !== 'all' && sample.metadata?.split !== split) continue;
    if (evaluated >= limit) break;
    let error = false;
    let matched = false;
    try {
      const score = scoreBcSample(sample, policy, {
        ...(options.seedPrefix === undefined ? {} : { seedPrefix: options.seedPrefix }),
        ...(options.params === undefined ? {} : { params: options.params }),
      });
      matched = score.matched;
      error = score.error;
    } catch {
      error = true;
    }
    collector.add(sample, matched, error);
    evaluated += 1;
    options.onProgress?.(evaluated);
  }
  return collector.summary();
}

/** In-memory convenience wrapper (tests and small fixtures). */
export function evaluateBcSamples(
  samples: readonly BcSample[],
  policy: SeasonsPolicy,
  options: BcEvalOptions = {},
): BcEvalSummary {
  const split = options.split ?? 'all';
  const limit = options.limit ?? Number.POSITIVE_INFINITY;
  const collector = new BcEvalCollector();
  let evaluated = 0;
  for (const sample of samples) {
    if (split !== 'all' && sample.metadata?.split !== split) continue;
    if (evaluated >= limit) break;
    let error = false;
    let matched = false;
    try {
      const score = scoreBcSample(sample, policy, {
        ...(options.seedPrefix === undefined ? {} : { seedPrefix: options.seedPrefix }),
        ...(options.params === undefined ? {} : { params: options.params }),
      });
      matched = score.matched;
      error = score.error;
    } catch {
      error = true;
    }
    collector.add(sample, matched, error);
    evaluated += 1;
    options.onProgress?.(evaluated);
  }
  return collector.summary();
}

/** Stream `BcSample` JSONL records from a plain or gzip file. */
export async function* readBcSamples(file: string): AsyncGenerator<BcSample> {
  const source = createReadStream(file);
  const input = file.endsWith('.gz') ? source.pipe(createGunzip()) : source;
  const lines = createInterface({ input, crlfDelay: Number.POSITIVE_INFINITY });
  try {
    for await (const line of lines) {
      const trimmed = line.trim();
      if (trimmed.length === 0) continue;
      yield JSON.parse(trimmed) as BcSample;
    }
  } finally {
    lines.close();
    if (input !== source) input.destroy();
    source.destroy();
  }
}
