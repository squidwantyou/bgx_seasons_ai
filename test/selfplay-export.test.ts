import { describe, expect, it } from 'vitest';
import { seasons } from '@bgx/seasons/server/engine';

import { createRng } from '../src/rng.js';
import { actorOf } from '../src/engine/actor.js';
import { generateCandidatesV2 } from '../src/policy/candidates-v2.js';
import { fairDraftInfo } from '../src/policy/draft-info.js';
import type { DecisionTrace } from '../src/policy/decide.js';
import {
  buildSelfPlaySample,
  selectWinnerSamples,
  selfPlaySplit,
} from '../src/training/selfplay-export.js';
import type { BcSample } from '../src/training/bc-export.js';

function draftTrace(matchId: string): DecisionTrace {
  const state = seasons.setup(2, { pool: 'standard' }, createRng(`selfplay-export:${matchId}`));
  const actor = actorOf(state);
  if (actor === null) throw new Error('no draft actor');
  const view = seasons.view(state, actor, true);
  const candidates = generateCandidatesV2(view, actor).map((entry) => entry.action);
  const index = 1;
  const action = candidates[index];
  if (action === undefined) throw new Error('not enough candidates');
  return {
    seed: matchId,
    seq: 0,
    actor,
    view,
    candidates,
    decision: { action, candidateIndex: index, score: 1 },
    rngSeed: matchId,
  };
}

function sampleFor(matchId: string, seat: number): BcSample {
  const trace = draftTrace(matchId);
  const base = buildSelfPlaySample(trace, fairDraftInfo(trace.actor, [trace.view]), {
    matchId,
    split: 'train',
    engineFingerprint: 'selfplay:test',
  });
  if (base === null) throw new Error('expected a decision sample');
  return { ...base, metadata: { ...base.metadata, seat } };
}

describe('self-play winner imitation export', () => {
  it('builds an exact BC sample from a self-play trace', () => {
    const trace = draftTrace('m-self');
    const sample = buildSelfPlaySample(trace, fairDraftInfo(trace.actor, [trace.view]), {
      matchId: 'm-self',
      split: 'val',
      engineFingerprint: 'selfplay:test',
    });
    expect(sample).not.toBeNull();
    expect(sample!.metadata.matchId).toBe('m-self');
    expect(sample!.metadata.seat).toBe(trace.actor);
    expect(sample!.humanIndex).toBe(1);
    expect(sample!.matchKind).toBe('exact');
    expect(sample!.forced).toBe(false);
  });

  it('keeps only decisions by the winning seat and none on a draw', () => {
    const seat0 = sampleFor('m-s0', 0);
    const seat1 = sampleFor('m-s1', 1);
    const all = [seat0, seat1, { ...seat0 }];
    expect(selectWinnerSamples(all, 1)).toHaveLength(1);
    expect(selectWinnerSamples(all, 1)[0]!.metadata.seat).toBe(1);
    expect(selectWinnerSamples(all, 0)).toHaveLength(2);
    expect(selectWinnerSamples(all, null)).toEqual([]);
  });

  it('assigns val every valEvery-th game', () => {
    expect(selfPlaySplit(0, 5)).toBe('train');
    expect(selfPlaySplit(4, 5)).toBe('val');
    expect(selfPlaySplit(5, 5)).toBe('train');
  });
});
