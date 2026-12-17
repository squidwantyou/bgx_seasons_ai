import { describe, expect, it } from 'vitest';
import zlib from 'node:zlib';
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { createRng } from '../src/rng.js';
import { actorOf } from '../src/engine/actor.js';
import { stableStringify } from '../src/policy/candidates.js';
import { generateCandidatesV2 } from '../src/policy/candidates-v2.js';
import { fairDraftInfo } from '../src/policy/draft-info.js';
import {
  exportBcMatch,
  isDecisionAction,
  matchHumanAction,
  splitForMatch,
  type BcDumpAction,
  type BcDumpFrame,
} from '../src/training/bc-export.js';

interface DraftDump {
  frames: BcDumpFrame[];
  actions: BcDumpAction[];
  /** views[frameIndex][seat] */
  views: SeasonsGameView[][];
}

function frameOf(state: SeasonsState): BcDumpFrame['snap'] {
  return zlib.gzipSync(Buffer.from(JSON.stringify(state))).toString('hex');
}

function buildDraftDump(seed: string, playerCount: number): DraftDump {
  let state = seasons.setup(playerCount, { pool: 'standard' }, createRng(seed));
  const frames: BcDumpFrame[] = [];
  const actions: BcDumpAction[] = [];
  const views: SeasonsGameView[][] = [];
  let seq = 0;
  while (state.phase === 'draft') {
    frames.push({ state_seq: seq, snap: frameOf(state) });
    const frameViews = Array.from({ length: playerCount }, (_unused, seat) =>
      seasons.view(state, seat, true),
    );
    views.push(frameViews);
    const actor = actorOf(state);
    if (actor === null) throw new Error('actorOf returned null in draft');
    const actorView = frameViews[actor]!;
    const candidate = generateCandidatesV2(actorView, actor)[0];
    if (!candidate) throw new Error('no v2 draft candidate');
    actions.push({ seq, seat: actor, payload: JSON.stringify(candidate.action) });
    const reduced = seasons.reduce(state, actor, candidate.action, {
      now: 0,
      rng: createRng(`${seed}:${seq}`),
    });
    if (!reduced.ok) throw new Error(`illegal draft action ${reduced.code}: ${reduced.message}`);
    state = reduced.state;
    seq += 1;
  }
  return { frames, actions, views };
}

describe('BC 样本导出', () => {
  it('每个轮抽决策都导出精确样本，并带该座位当时可见的轮抽知识', () => {
    const dump = buildDraftDump('bc-export', 2);
    const result = exportBcMatch({
      matchId: 'm-2p',
      engineFingerprint: 'fp',
      frames: dump.frames,
      actions: dump.actions,
    });
    expect(dump.actions.length).toBe(18);
    expect(result.samples.length).toBe(dump.actions.length);
    expect(result.summary).toMatchObject({
      matchId: 'm-2p',
      actions: 18,
      samples: 18,
      exact: 18,
      paymentOnly: 0,
      forced: 0,
      skippedBadPayload: 0,
      skippedNonDecision: 0,
      skippedNoFrame: 0,
      skippedBadCandidates: 0,
      byPhase: { draft: 18 },
    });
    let withKnowledge = 0;
    for (let index = 0; index < result.samples.length; index += 1) {
      const sample = result.samples[index]!;
      const action = dump.actions[index]!;
      const human = JSON.parse(action.payload) as SeasonsAction;
      expect(sample.forced).toBe(false);
      expect(sample.matchKind).toBe('exact');
      expect(sample.metadata).toMatchObject({
        sampleVersion: 2,
        generatorVersion: 'candidates-v2',
        engineFingerprint: 'fp',
        matchId: 'm-2p',
        seat: action.seat,
        seq: action.seq,
        split: splitForMatch('m-2p'),
        playerCount: 2,
      });
      expect(sample.phase).toBe('draft');
      expect(stableStringify(sample.candidates[sample.humanIndex])).toBe(stableStringify(human));
      const seatViews = dump.views
        .slice(0, index + 1)
        .map((frameViews) => frameViews[action.seat]!);
      expect(sample.draftInfo).toEqual(fairDraftInfo(action.seat, seatViews));
      // At frame index i, the observer's own round is i+1 for alternating 2p picks.
      const round = Math.floor(index / 2);
      const roundInfo = sample.draftInfo.knownOpponentPicks.filter((pick) => pick.round <= round);
      expect(roundInfo.length).toBe(Math.max(0, round - 1));
      if (sample.draftInfo.knownOpponentPicks.length > 0) withKnowledge += 1;
    }
    expect(withKnowledge).toBeGreaterThan(0);
  });

  it('候选里没有的人类动作追加到末尾并标记 forced，同时跳过非决策动作与缺帧动作', () => {
    const dump = buildDraftDump('bc-forced', 2);
    const actions = dump.actions.map((action) => ({ ...action }));
    const odd: SeasonsAction = { type: 'draft-pick', cardUid: 999999 };
    actions[0] = { ...actions[0]!, payload: JSON.stringify(odd) };
    actions.push({ seq: 18, seat: 0, payload: JSON.stringify({ type: 'resign' }) });
    actions.push({ seq: 19, seat: 0, payload: JSON.stringify({ type: 'draft-pick', cardUid: 1 }) });

    const result = exportBcMatch({
      matchId: 'm-forced',
      engineFingerprint: 'fp',
      frames: dump.frames,
      actions,
    });
    expect(result.samples.length).toBe(18);
    const forcedSample = result.samples[0]!;
    expect(forcedSample.matchKind).toBe('forced');
    expect(forcedSample.forced).toBe(true);
    expect(forcedSample.humanIndex).toBe(forcedSample.candidates.length - 1);
    expect(stableStringify(forcedSample.candidates[forcedSample.humanIndex])).toBe(stableStringify(odd));
    expect(result.summary).toMatchObject({
      actions: 20,
      samples: 18,
      exact: 17,
      forced: 1,
      skippedNonDecision: 1,
      skippedNoFrame: 1,
    });
  });

  it('坏 payload 与缺帧不产生样本，计数单独统计', () => {
    const dump = buildDraftDump('bc-bad', 2);
    const actions = dump.actions.slice(0, 3);
    actions[1] = { ...actions[1]!, payload: '{not-json' };
    actions[2] = { ...actions[2]!, seq: 3 };
    const result = exportBcMatch({
      matchId: 'm-bad',
      engineFingerprint: 'fp',
      frames: dump.frames.slice(0, 2),
      actions,
    });
    expect(result.samples.length).toBe(1);
    expect(result.summary.skippedBadPayload).toBe(1);
    expect(result.summary.skippedNoFrame).toBe(1);
  });

  it('isDecisionAction 跳过 resign/undo/console 系列', () => {
    expect(isDecisionAction({ type: 'resign' })).toBe(false);
    expect(isDecisionAction({ type: 'undo' })).toBe(false);
    expect(isDecisionAction({ type: 'draft-pick', cardUid: 1 })).toBe(true);
  });

  it('splitForMatch 由 matchId 确定性决定，整局不跨 train/val，约 80/20', () => {
    expect(splitForMatch('m-2p')).toBe(splitForMatch('m-2p'));
    let val = 0;
    for (let index = 0; index < 1000; index += 1) {
      if (splitForMatch(`match-${index}`) === 'val') val += 1;
    }
    expect(val).toBeGreaterThan(120);
    expect(val).toBeLessThan(280);
  });
});

describe('matchHumanAction', () => {
  it('支付来源不同的同一动作算 payment_only，不追加候选', () => {
    const candidates = [
      { type: 'transmute', element: 'water', paidSources: [{ source: 'reserve', element: 'water' }] },
    ] as unknown as SeasonsAction[];
    const human = { type: 'transmute', element: 'water' } as SeasonsAction;
    const match = matchHumanAction(candidates, human);
    expect(match.matchKind).toBe('payment_only');
    expect(match.index).toBe(0);
    expect(match.forced).toBe(false);
    expect(match.candidates).toHaveLength(1);
  });

  it('非支付字段不同算 forced；数组顺序不参与宽松匹配', () => {
    const candidates = [
      { type: 'transmute', element: 'water' },
      {
        type: 'organize-all',
        years: [
          [1, 2, 3],
          [4, 5, 6],
          [7, 8, 9],
        ],
      },
    ] as unknown as SeasonsAction[];
    const wrongElement = { type: 'transmute', element: 'fire' } as SeasonsAction;
    const wrongMatch = matchHumanAction(candidates, wrongElement);
    expect(wrongMatch.matchKind).toBe('forced');
    expect(wrongMatch.index).toBe(candidates.length);
    expect(wrongMatch.candidates[wrongMatch.index]).toBe(wrongElement);

    const innerReordered = {
      type: 'organize-all',
      years: [
        [1, 3, 2],
        [4, 5, 6],
        [7, 8, 9],
      ],
    } as unknown as SeasonsAction;
    expect(matchHumanAction(candidates, innerReordered).matchKind).toBe('exact');

    const reorderedYears = {
      type: 'organize-all',
      years: [
        [1, 2, 3],
        [7, 8, 9],
        [4, 5, 6],
      ],
    } as unknown as SeasonsAction;
    expect(matchHumanAction(candidates, reorderedYears).matchKind).toBe('forced');
  });
});
