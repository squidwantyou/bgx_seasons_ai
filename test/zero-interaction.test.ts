import { describe, expect, it } from 'vitest';
import type { SeasonsAction, SeasonsCardView, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { runA2Game } from '../src/engine/a2.js';
import { cardDefOf, scoreAction } from '../src/policy/features.js';
import { DEFAULT_DRAFT_MODEL } from '../src/draft/default-model.js';
import { draftCardScore } from '../src/draft/model.js';
import { cardKeyOf, createScoreContextV3, scoreActionV3, seasonOfMonth } from '../src/policy/features-v3.js';
import { HeuristicPolicy } from '../src/policy/heuristic.js';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import { defaultParams } from '../src/policy/params.js';
import { canonicalGenomeV3Object, defaultGenomeV3Params, makeGenomeV3 } from '../src/policy/schema3.js';

const EPSILON = 1e-9;

function expectSameScore(v1: number, v3: number, label: string): void {
  if (!Number.isFinite(v1) || !Number.isFinite(v3)) {
    expect(v3, label).toBe(v1);
    return;
  }
  // 公式的乘法顺序不同，允许 1e-12 量级的浮点差异。
  expect(Math.abs(v3 - v1), label).toBeLessThanOrEqual(EPSILON);
}

describe('Genome v3 零交互等价', () => {
  it('默认 genome 的每个候选分数与 heuristic-v1 一致', () => {
    const params = defaultGenomeV3Params();
    let checked = 0;
    for (const seed of ['v3-zero:0', 'v3-zero:1', 'v3-zero:2']) {
      runA2Game({
        seed,
        policy: new HeuristicPolicy(),
        params: defaultParams(),
        maxSteps: 1000,
        onDecision: (trace) => {
          const context = createScoreContextV3(trace.view, trace.actor, params, { draftPrior: false });
          for (const candidate of trace.candidates) {
            const v1 = scoreAction(candidate, trace.view, trace.actor, defaultParams().weights);
            const v3 = scoreActionV3(candidate, trace.view, trace.actor, params, context);
            expectSameScore(v1, v3, `${seed}:${trace.seq}:${candidate.type}`);
            checked += 1;
          }
        },
      });
    }
    // 三局完整对局至少有几百个决策；防止回调意外没跑。
    expect(checked).toBeGreaterThan(500);
  });

  it('默认 genome 的 v3 策略走出的对局与 v1 完全一致', () => {
    const v3Params = defaultGenomeV3Params();
    for (const seed of ['v3-zero-policy:0', 'v3-zero-policy:1', 'v3-zero-policy:2', 'v3-zero-policy:3']) {
      const v1 = runA2Game({
        seed,
        policy: new HeuristicPolicy(),
        params: defaultParams(),
        maxSteps: 1000,
        keepTrace: true,
      });
      const v3 = runA2Game({
        seed,
        policy: new HeuristicPolicyV3(v3Params, { draftPrior: false }),
        maxSteps: 1000,
        keepTrace: true,
      });
      expect(v3.trace, seed).toEqual(v1.trace);
      expect(v3.finalStateHash, seed).toBe(v1.finalStateHash);
      expect(v3.traceHash, seed).toBe(v1.traceHash);
    }
  });
});

  it('默认开启因果 draft prior，替换 genome 的 draft 残差', () => {
    const params = defaultGenomeV3Params();
    let checked = 0;
    runA2Game({
      seed: 'v3-draft-prior:0',
      policy: new HeuristicPolicy(),
      params: defaultParams(),
      maxSteps: 1000,
      onDecision: (trace) => {
        const withPrior = createScoreContextV3(trace.view, trace.actor, params);
        const legacy = createScoreContextV3(trace.view, trace.actor, params, { draftPrior: false });
        for (const action of trace.candidates) {
          if (action.type !== 'draft-pick') continue;
          const actual = scoreActionV3(action, trace.view, trace.actor, params, withPrior);
          const old = scoreActionV3(action, trace.view, trace.actor, params, legacy);
          expect(Number.isFinite(actual)).toBe(true);
          if (Math.abs(actual - old) > EPSILON) checked += 1;
        }
      },
    });
    expect(checked).toBeGreaterThan(0);
  });

describe('Genome v3 交互项接线', () => {
  it('非零 timeBias/cardTime/macro 会按公式改变 summon 分数', () => {
    let probe:
      | {
          action: Extract<SeasonsAction, { type: 'summon' }>;
          view: SeasonsGameView;
          seat: number;
          card: SeasonsCardView;
        }
      | undefined;
    for (let attempt = 0; attempt < 5 && !probe; attempt += 1) {
      runA2Game({
        seed: `v3-interaction:${attempt}`,
        policy: new HeuristicPolicy(),
        params: defaultParams(),
        maxSteps: 1000,
        onDecision: (trace) => {
          if (probe) return;
          for (const action of trace.candidates) {
            if (action.type !== 'summon') continue;
            const card = trace.view.players[trace.actor]?.hand?.find((item) => item.u === action.cardUid);
            if (card) {
              probe = { action, view: trace.view, seat: trace.actor, card };
              return;
            }
          }
        },
      });
    }
    if (!probe) throw new Error('没有找到可召唤的样本');

    const base = defaultGenomeV3Params();
    const season = seasonOfMonth(probe.view.month);
    const cardId = cardKeyOf(probe.card);
    const group =
      cardDefOf(probe.card)?.type === 'magic_item' ? 'summon_magic' : 'summon_familiar';

    const raw = canonicalGenomeV3Object(base);
    const timeBias = raw['timeBias'] as number[];
    timeBias[season] = (timeBias[season] ?? 0) + 1.5;
    const cardTime = raw['cardTime'] as Record<string, number[]>;
    const vector = cardTime[String(cardId)];
    if (!vector) throw new Error(`缺少 cardTime ${cardId}`);
    vector[season] = (vector[season] ?? 0) + 2;
    const macro = raw['macro'] as Record<string, { self: Record<string, number> }>;
    const table = macro[group];
    if (!table) throw new Error(`缺少 macro ${group}`);
    table.self['hand'] = (table.self['hand'] ?? 0) + 3;

    const changed = makeGenomeV3(raw).params;
    const before = scoreActionV3(probe.action, probe.view, probe.seat, base);
    const after = scoreActionV3(probe.action, probe.view, probe.seat, changed);
    const hand = Math.min(probe.view.players[probe.seat]?.handCount ?? 0, 9) / 9;
    expect(after - before).toBeCloseTo(1.5 + 2 + 3 * hand, 9);
  });
});
