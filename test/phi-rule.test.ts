import { describe, expect, it } from 'vitest';
import {
  ELEMENTS,
  type Element,
  type SeasonsAction,
  type SeasonsGameView,
  type SeasonsPlayerView,
} from '@bgx/seasons/protocol/seasons';
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';
import { CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import { BADGE_PENALTY, HAND_PENALTY } from '@bgx/seasons/server/rules/const';
import { createRng } from '../src/rng.js';
import { actorOf } from '../src/engine/actor.js';
import { generateCandidatesV2 } from '../src/policy/candidates-v2.js';
import { computePhiRule, effectiveReserve } from '../src/nn/phi-rule.js';

const DELTA_DIMS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14] as const;

interface Sample {
  before: SeasonsGameView;
  after: SeasonsGameView;
  action: SeasonsAction;
  seat: number;
  phi: number[];
  exact: boolean[];
}

function playedPoints(player: SeasonsPlayerView): number {
  return player.played.reduce((sum, card) => {
    const def = CARD_BY_ID.get(card.printedId ?? card.i);
    return sum + (def?.points ?? 0);
  }, 0);
}

function badgePenalty(player: SeasonsPlayerView): number {
  const index = Math.max(0, Math.min(player.badgesUsed, BADGE_PENALTY.length - 1));
  return BADGE_PENALTY[index] ?? 0;
}

function handSize(player: { hand: readonly unknown[] | null }): number {
  return player.hand?.length ?? 0;
}

function expectedDelta(sample: Sample, index: number): number {
  const { before, after, seat } = sample;
  const b = before.players[seat]!;
  const a = after.players[seat]!;
  if (index >= 0 && index <= 3) {
    const element = ELEMENTS[index] as Element;
    const eb = effectiveReserve(before, seat)[element];
    const ea = effectiveReserve(after, seat)[element];
    return (ea - eb) / 5;
  }
  switch (index) {
    case 4:
      return (a.crystals - b.crystals) / 10;
    case 5:
      return (a.gauge - b.gauge) / 10;
    case 6:
      return (handSize(a) - handSize(b)) / 10;
    case 7:
      return (a.played.length - b.played.length) / 10;
    case 8:
      return (playedPoints(a) - playedPoints(b)) / 10;
    case 9:
      return ((handSize(a) - handSize(b)) * HAND_PENALTY) / 10;
    case 10:
      return (badgePenalty(a) - badgePenalty(b)) / 10;
    case 13: {
      const afterReserve = effectiveReserve(after, seat);
      const min = Math.min(...ELEMENTS.map((element) => afterReserve[element]));
      return Math.max(0, min) / 5;
    }
    case 14: {
      const gauge = Math.max(0, Math.min(15, a.gauge));
      const slots = Math.max(0, gauge - a.played.length);
      return slots / 3;
    }
    default:
      throw new Error(`no expected value for dim ${index}`);
  }
}

function collectSamples(seed: string, want: number): Sample[] {
  const samples: Sample[] = [];
  const rng = createRng(seed);
  for (let game = 0; game < 40 && samples.length < want; game += 1) {
    let state: SeasonsState = seasons.setup(2, { pool: 'standard' }, createRng(`${seed}:g${game}:setup`));
    let seq = 0;
    while (samples.length < want && state.phase !== 'ended' && !seasons.finished(state)) {
      const actor = actorOf(state);
      if (actor === null) break;
      const view = seasons.view(state, actor, true);
      const candidates = generateCandidatesV2(view, actor);
      if (candidates.length === 0) break;

      if (state.phase === 'play' && seq % 5 === 0) {
        const sampleRng = createRng(`${seed}:g${game}:s${seq}`);
        const picked = new Set<number>();
        for (let attempt = 0; attempt < 8 && picked.size < 8; attempt += 1) {
          const choice = sampleRng.int(candidates.length);
          if (picked.has(choice)) continue;
          picked.add(choice);
          const action = candidates[choice]!.action;
          const reduced = seasons.reduce(state, actor, action, {
            now: 0,
            rng: createRng(`${seed}:g${game}:s${seq}:${choice}`),
          });
          if (!reduced.ok) continue;
          const after = seasons.view(reduced.state, actor, true);
          const rule = computePhiRule(view, actor, action);
          samples.push({
            before: view,
            after,
            action,
            seat: actor,
            phi: rule.phi,
            exact: rule.exact,
          });
        }
      }

      // 推进一步，保持随机但不是完全乱走（有候选就用随机一个）。
      let advanced = false;
      for (let attempt = 0; attempt < 8; attempt += 1) {
        const action = candidates[rng.int(candidates.length)]!.action;
        const reduced = seasons.reduce(state, actor, action, {
          now: 0,
          rng: createRng(`${seed}:g${game}:w${seq}:${attempt}`),
        });
        if (!reduced.ok) continue;
        state = reduced.state;
        advanced = true;
        break;
      }
      if (!advanced) break;
      seq += 1;
    }
  }
  return samples;
}

describe('φ_rule 与引擎对拍', () => {
  it('200 个随机局面：标记为 exact 的维度全部与引擎一致', () => {
    const samples = collectSamples('phi-rule-parity', 200);
    expect(samples.length).toBeGreaterThanOrEqual(200);
    const mismatches: string[] = [];
    const actionTypes = new Set<string>();
    let checkedDims = 0;
    for (const sample of samples) {
      expect(sample.phi).toHaveLength(16);
      expect(sample.exact).toHaveLength(16);
      actionTypes.add(sample.action.type);
      for (const dim of DELTA_DIMS) {
        if (!sample.exact[dim]) continue;
        checkedDims += 1;
        const expected = expectedDelta(sample, dim);
        const actual = sample.phi[dim]!;
        if (Math.abs(actual - expected) > 1e-9) {
          mismatches.push(
            `${sample.action.type} ${sample.action.type === 'draft-pick' || sample.action.type === 'summon' ||
              sample.action.type === 'activate' ? JSON.stringify(sample.action) : ''} ` +
            `dim=${dim} phi=${actual} actual=${expected} month=${sample.before.month}`,
          );
        }
      }
      if (sample.exact[12]) {
        const expected = sample.before.month >= 33 ? 1 : 0;
        if (sample.phi[12] !== expected) {
          mismatches.push(`dim=12 phi=${sample.phi[12]} actual=${expected}`);
        }
      }
      if (mismatches.length > 20) break;
    }
    expect(mismatches).toEqual([]);
    expect(checkedDims).toBeGreaterThan(200);
    expect(actionTypes.size).toBeGreaterThanOrEqual(5);
  }, 180_000);
});
