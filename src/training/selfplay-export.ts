/**
 * Self-play winner imitation export (T9.21).
 *
 * Human BC reached ~15% against the online champion; teacher distillation
 * (champion as teacher) is off-limits by the 2026-12-08 ruling. This module
 * lets the network play itself and keep only the winning side's decisions as
 * supervised labels, the simplest expert-iteration loop that never touches
 * the champion's labels.
 *
 * Output uses the same `BcSample`/`BcShardRecord` contract as the human and
 * teacher exports so `bc:train` needs no changes.
 */
import type { DecisionTrace } from '../policy/decide.js';
import type { FairDraftInfo } from '../policy/draft-info.js';
import type { BcSample, BcSplit } from './bc-export.js';
import { buildPolicySample, teacherSplit } from './teacher-export.js';
import type { TeacherSampleMeta } from './teacher-export.js';

/** Build a BC sample from a self-play decision trace (exact label). */
export function buildSelfPlaySample(
  trace: DecisionTrace,
  draftInfo: FairDraftInfo,
  meta: TeacherSampleMeta,
): BcSample | null {
  return buildPolicySample(trace, draftInfo, meta, 'selfplay');
}

/**
 * Keep only decisions made by the winning seat. Draws / missing winners keep
 * nothing (the game contributes no labels).
 */
export function selectWinnerSamples(
  samples: readonly BcSample[],
  winner: number | null,
): BcSample[] {
  if (winner === null || !Number.isInteger(winner)) return [];
  return samples.filter((sample) => sample.metadata.seat === winner);
}

/** Train/val split by game index; same deterministic rule as teacher export. */
export function selfPlaySplit(index: number, valEvery: number): BcSplit {
  return teacherSplit(index, valEvery);
}
