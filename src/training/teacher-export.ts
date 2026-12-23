/**
 * Teacher self-play BC export (T9.21).
 *
 * The first NN experiment learned from 36k human decisions and reached ~15%
 * against the online champion (HeuristicPolicyV3). This module turns the
 * champion's own decisions into the exact same `BcSample`/`BcShardRecord`
 * contract so `bc:train` can distill the stronger teacher without touching
 * the trainer or the shard format.
 *
 * Decisions are encoded with the same candidate generator (v2) and the same
 * per-decision `DraftKnowledgeBook` observation order that `strength-eval`
 * feeds the NN at inference time.
 */
import type { DecisionTrace } from '../policy/decide.js';
import type { FairDraftInfo } from '../policy/draft-info.js';
import type { BcSample, BcSplit } from './bc-export.js';
import { BC_GENERATOR_VERSION, BC_SAMPLE_VERSION, isDecisionAction } from './bc-export.js';

export interface TeacherSampleMeta {
  readonly matchId: string;
  readonly split: BcSplit;
  readonly engineFingerprint: string;
}

/**
 * Convert one decision trace into a BC sample. Shared by the teacher export
 * and the self-play export; returns null for bookkeeping actions
 * (resign/undo/console) that are never imitated.
 */
export function buildPolicySample(
  trace: DecisionTrace,
  draftInfo: FairDraftInfo,
  meta: TeacherSampleMeta,
  label = 'policy',
): BcSample | null {
  const index = trace.decision.candidateIndex;
  const action = trace.candidates[index];
  if (action === undefined || JSON.stringify(action) !== JSON.stringify(trace.decision.action)) {
    throw new Error(
      `${label} export: decision action does not match candidate ${index} ` +
        `at seed=${trace.seed} seq=${trace.seq}`,
    );
  }
  if (!isDecisionAction(action)) return null;
  return {
    metadata: {
      sampleVersion: BC_SAMPLE_VERSION,
      generatorVersion: BC_GENERATOR_VERSION,
      engineFingerprint: meta.engineFingerprint,
      matchId: meta.matchId,
      seat: trace.actor,
      seq: trace.seq,
      split: meta.split,
      playerCount: trace.view.playerCount,
    },
    phase: trace.view.phase,
    view: trace.view,
    draftInfo,
    candidates: trace.candidates,
    humanAction: action,
    humanIndex: index,
    matchKind: 'exact',
    forced: false,
  };
}

/** Convert one teacher (HeuristicPolicyV3) decision trace into a BC sample. */
export function buildTeacherSample(
  trace: DecisionTrace,
  draftInfo: FairDraftInfo,
  meta: TeacherSampleMeta,
): BcSample | null {
  return buildPolicySample(trace, draftInfo, meta, 'teacher');
}

/** Inclusive-start / exclusive-end helper for the train/val game split. */
export function teacherSplit(index: number, valEvery: number): BcSplit {
  if (!Number.isInteger(valEvery) || valEvery < 2) {
    throw new Error(`teacher export: valEvery must be an integer >= 2, got ${valEvery}`);
  }
  return index % valEvery === valEvery - 1 ? 'val' : 'train';
}

/** Phase histogram of the produced samples, used by the CLI summary. */
export function countByPhase(samples: readonly BcSample[]): Record<string, number> {
  const out: Record<string, number> = {};
  for (const sample of samples) out[sample.phase] = (out[sample.phase] ?? 0) + 1;
  return out;
}
