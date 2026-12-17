/**
 * Offline BC sample export.
 *
 * A sample pairs the view at the decision (before the action), the v2
 * candidate set, the human action's index, and the visible draft knowledge
 * φ_rule can use. The knowledge is derived from the observer's own view
 * sequence, so frames must be fed in ascending state order.
 */
import { createHash } from 'node:crypto';
import zlib from 'node:zlib';
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { stableStringify } from '../policy/candidates.js';
import { generateCandidatesV2 } from '../policy/candidates-v2.js';
import { DraftKnowledgeTracker, type FairDraftInfo } from '../policy/draft-info.js';

export const BC_SAMPLE_VERSION = 2;
export const BC_GENERATOR_VERSION = 'candidates-v2';

/** Deterministic 80/20 split by match, so no match ever crosses train/val. */
export type BcSplit = 'train' | 'val';

/** 1 in 5 matches is validation, keyed by the match id (stable as data grows). */
export function splitForMatch(matchId: string): BcSplit {
  const digest = createHash('sha256').update(matchId).digest();
  return digest.readUInt32BE(0) % 5 === 0 ? 'val' : 'train';
}

/** One frame row from the dump: state_seq is the action seq offset by the match base. */
export interface BcDumpFrame {
  readonly state_seq: number;
  /** hex-encoded gzip of the engine's serialized state snapshot */
  readonly snap: string;
}

export interface BcDumpAction {
  readonly seq: number;
  readonly seat: number;
  /** JSON string of the action the human submitted */
  readonly payload: string;
}

export interface BcSampleMetadata {
  readonly sampleVersion: number;
  readonly generatorVersion: string;
  readonly engineFingerprint: string;
  readonly matchId: string;
  readonly seat: number;
  readonly seq: number;
  /** Deterministic match-level 80/20 split (hash of matchId). */
  readonly split: BcSplit;
  readonly playerCount: number;
}

export type BcMatchKind = 'exact' | 'payment_only' | 'forced';

export interface BcSample {
  readonly metadata: BcSampleMetadata;
  readonly phase: SeasonsGameView['phase'];
  readonly view: SeasonsGameView;
  readonly draftInfo: FairDraftInfo;
  /** Immutable candidate set; a forced human action is appended at the end. */
  readonly candidates: readonly SeasonsAction[];
  readonly humanAction: SeasonsAction;
  readonly humanIndex: number;
  readonly matchKind: BcMatchKind;
  /** True only when the human action was absent from the generated candidates. */
  readonly forced: boolean;
}

export interface HumanMatch {
  readonly candidates: readonly SeasonsAction[];
  readonly index: number;
  readonly matchKind: BcMatchKind;
  readonly forced: boolean;
}

export interface BcExportSummary {
  readonly matchId: string;
  readonly actions: number;
  readonly samples: number;
  readonly exact: number;
  readonly paymentOnly: number;
  readonly forced: number;
  readonly skippedBadPayload: number;
  readonly skippedNonDecision: number;
  readonly skippedNoFrame: number;
  readonly skippedBadCandidates: number;
  readonly byPhase: Readonly<Record<string, number>>;
}

export interface BcExportResult {
  readonly samples: BcSample[];
  readonly summary: BcExportSummary;
}

export interface ExportBcMatchOptions {
  readonly matchId: string;
  readonly engineFingerprint: string;
  readonly frames: readonly BcDumpFrame[];
  readonly actions: readonly BcDumpAction[];
}

const PAYMENT_KEYS = new Set(['paidSources', 'paidElements', 'discountedElements']);
const NON_DECISION_ACTION = /^(resign|undo|console(?:-|$))/;

/** resign/undo/console are bookkeeping, not decisions to imitate. */
export function isDecisionAction(action: SeasonsAction): boolean {
  const type = (action as { type?: unknown }).type;
  return typeof type === 'string' && !NON_DECISION_ACTION.test(type);
}

function stripPayment(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(stripPayment);
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [key, item] of Object.entries(value as Record<string, unknown>)) {
      if (item === undefined || PAYMENT_KEYS.has(key)) continue;
      out[key] = stripPayment(item);
    }
    return out;
  }
  return value;
}

/**
 * organize-all 的 `years` 外层 3 个槽位有位置语义（第 1/2/3 年），
 * 但每年内部 3 张牌是集合：UI 按点击顺序发送，引擎不看顺序。
 * 其余动作的数组顺序（支付来源等）不在 canonical 形式里排序。
 */
export function canonicalizeDecisionAction(action: SeasonsAction): SeasonsAction {
  if (action.type !== 'organize-all') return action;
  const years = action.years;
  if (!Array.isArray(years) || years.length !== 3) return action;
  return {
    ...action,
    years: years.map((year) =>
      Array.isArray(year) ? [...year].sort((a, b) => a - b) : year,
    ) as typeof years,
  };
}

/**
 * Find the human action in the candidate list. Payment sources are ignored
 * only for the second pass; array order is never sorted, except the inner
 * set within one organize-all year (outer year positions stay positional).
 */
export function matchHumanAction(
  candidates: readonly SeasonsAction[],
  human: SeasonsAction,
): HumanMatch {
  const normalizedHuman = canonicalizeDecisionAction(human);
  const exactKey = stableStringify(normalizedHuman);
  const exactIndex = candidates.findIndex(
    (candidate) => stableStringify(canonicalizeDecisionAction(candidate)) === exactKey,
  );
  if (exactIndex >= 0) {
    return { candidates: [...candidates], index: exactIndex, matchKind: 'exact', forced: false };
  }
  const looseKey = stableStringify(stripPayment(normalizedHuman));
  const looseIndex = candidates.findIndex(
    (candidate) =>
      stableStringify(stripPayment(canonicalizeDecisionAction(candidate))) === looseKey,
  );
  if (looseIndex >= 0) {
    return { candidates: [...candidates], index: looseIndex, matchKind: 'payment_only', forced: false };
  }
  return {
    candidates: [...candidates, human],
    index: candidates.length,
    matchKind: 'forced',
    forced: true,
  };
}

function decodeSnapshot(snap: string): SeasonsState {
  return JSON.parse(zlib.gunzipSync(Buffer.from(snap, 'hex')).toString()) as SeasonsState;
}

/**
 * Build BC samples for one match. `frames[].state_seq` must already be
 * offset from the match's first action seq (the DB dump convention). All
 * seats' trackers are fed every decoded frame so per-seat knowledge stays
 * exactly what that seat could have seen by that point.
 */
export function exportBcMatch(options: ExportBcMatchOptions): BcExportResult {
  const sortedActions = [...options.actions].sort((a, b) => a.seq - b.seq);
  const base = sortedActions.length > 0 ? sortedActions[0]!.seq : 0;

  interface ParsedAction {
    readonly entry: BcDumpAction;
    readonly action: SeasonsAction | null;
  }
  const parsed: ParsedAction[] = sortedActions.map((entry) => {
    try {
      const action = JSON.parse(entry.payload) as SeasonsAction;
      return { entry, action };
    } catch {
      return { entry, action: null };
    }
  });

  const wantedSeats = new Map<number, Set<number>>();
  let maxWantedState = -1;
  let skippedBadPayload = 0;
  let skippedNonDecision = 0;
  for (const item of parsed) {
    if (!item.action) {
      skippedBadPayload += 1;
      continue;
    }
    if (!isDecisionAction(item.action)) {
      skippedNonDecision += 1;
      continue;
    }
    const stateSeq = item.entry.seq - base;
    let seats = wantedSeats.get(stateSeq);
    if (!seats) {
      seats = new Set<number>();
      wantedSeats.set(stateSeq, seats);
    }
    seats.add(item.entry.seat);
    if (stateSeq > maxWantedState) maxWantedState = stateSeq;
  }

  const framesByState = new Map<number, BcDumpFrame>();
  for (const frame of options.frames) {
    if (!framesByState.has(frame.state_seq)) framesByState.set(frame.state_seq, frame);
  }
  const sortedFrames = [...framesByState.values()].sort((a, b) => a.state_seq - b.state_seq);

  const trackers = new Map<number, DraftKnowledgeTracker>();
  const decisionFrames = new Map<number, { view: SeasonsGameView; draftInfo: FairDraftInfo }>();
  for (const frame of sortedFrames) {
    if (frame.state_seq > maxWantedState) break;
    let state: SeasonsState;
    try {
      state = decodeSnapshot(frame.snap);
    } catch {
      // A corrupt frame leaves a hole in the observation sequence; later
      // states may carry incomplete draft knowledge. That is safer than
      // guessing, and the affected actions are counted as skippedNoFrame.
      continue;
    }
    const seats = wantedSeats.get(frame.state_seq);
    for (let seat = 0; seat < state.players.length; seat += 1) {
      let tracker = trackers.get(seat);
      if (!tracker) {
        tracker = new DraftKnowledgeTracker(seat);
        trackers.set(seat, tracker);
      }
      const view = seasons.view(state, seat, true);
      const info = tracker.observe(view);
      if (seats?.has(seat)) decisionFrames.set(frame.state_seq, { view, draftInfo: info });
    }
  }

  const samples: BcSample[] = [];
  const byPhase: Record<string, number> = {};
  let skippedNoFrame = 0;
  let skippedBadCandidates = 0;
  let exact = 0;
  let paymentOnly = 0;
  let forced = 0;

  for (const item of parsed) {
    if (!item.action || !isDecisionAction(item.action)) continue;
    const stateSeq = item.entry.seq - base;
    const frame = decisionFrames.get(stateSeq);
    if (!frame) {
      skippedNoFrame += 1;
      continue;
    }
    let generated: readonly SeasonsAction[];
    try {
      generated = generateCandidatesV2(frame.view, item.entry.seat).map((candidate) => candidate.action);
    } catch {
      skippedBadCandidates += 1;
      continue;
    }
    if (generated.length === 0) {
      skippedBadCandidates += 1;
      continue;
    }
    const match = matchHumanAction(generated, item.action);
    if (match.matchKind === 'exact') exact += 1;
    else if (match.matchKind === 'payment_only') paymentOnly += 1;
    else forced += 1;

    const sample: BcSample = {
      metadata: {
        sampleVersion: BC_SAMPLE_VERSION,
        generatorVersion: BC_GENERATOR_VERSION,
        engineFingerprint: options.engineFingerprint,
        matchId: options.matchId,
        seat: item.entry.seat,
        seq: item.entry.seq,
        split: splitForMatch(options.matchId),
        playerCount: frame.view.playerCount,
      },
      phase: frame.view.phase,
      view: frame.view,
      draftInfo: frame.draftInfo,
      candidates: match.candidates,
      humanAction: item.action,
      humanIndex: match.index,
      matchKind: match.matchKind,
      forced: match.forced,
    };
    samples.push(sample);
    byPhase[sample.phase] = (byPhase[sample.phase] ?? 0) + 1;
  }

  return {
    samples,
    summary: {
      matchId: options.matchId,
      actions: options.actions.length,
      samples: samples.length,
      exact,
      paymentOnly,
      forced,
      skippedBadPayload,
      skippedNonDecision,
      skippedNoFrame,
      skippedBadCandidates,
      byPhase,
    },
  };
}
