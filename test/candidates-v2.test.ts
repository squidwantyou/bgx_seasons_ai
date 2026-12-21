import { describe, expect, it } from 'vitest';
import type { SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';
import { createRng } from '../src/rng.js';
import { actorOf } from '../src/engine/actor.js';
import { generateCandidates } from '../src/policy/candidates.js';
import { generateCandidatesV2 } from '../src/policy/candidates-v2.js';

function reachPlay(seed: string): SeasonsState {
  let state = seasons.setup(2, { pool: 'standard' }, createRng(seed));
  let seq = 0;
  while (state.phase !== 'play' && !seasons.finished(state)) {
    const actor = actorOf(state);
    if (actor === null) throw new Error('actorOf returned null');
    const view = seasons.view(state, actor, true);
    const action = generateCandidates(view, actor)[0];
    if (!action) throw new Error(`no candidates at ${state.phase}`);
    const reduced = seasons.reduce(state, actor, action, {
      now: 0,
      rng: createRng(`${seed}:${seq + 1}`),
    });
    if (!reduced.ok) throw new Error(`illegal ${reduced.code}: ${reduced.message}`);
    state = reduced.state;
    seq += 1;
  }
  return state;
}

describe('候选生成器 v2', () => {
  it('card_list 只在 die_draw 非强制时给空选（避免引擎 choice_card_count）', () => {
    const cards = [
      { u: 101, i: 1 },
      { u: 102, i: 2 },
    ];
    const makeView = (key: string, options: Record<string, unknown>): SeasonsGameView =>
      ({
        phase: 'play',
        players: [
          { seat: 0, isYou: true, hand: cards, played: [] },
          { seat: 1, isYou: false, hand: [], played: [] },
        ],
        pendingChoice: {
          kind: 'card_list',
          key,
          choosingSeat: 0,
          options: { cards, keep: 1, ...options },
        },
      }) as unknown as SeasonsGameView;
    const hasEmpty = (key: string, options: Record<string, unknown>): boolean =>
      generateCandidatesV2(makeView(key, options), 0).some(
        (item) =>
          item.action.type === 'resolve-choice' &&
          Array.isArray(item.action.choice) &&
          item.action.choice.length === 0,
      );
    expect(hasEmpty('die_draw', { mandatoryKeep: false })).toBe(true);
    expect(hasEmpty('die_draw', { mandatoryKeep: true })).toBe(false);
    expect(hasEmpty('other_key', {})).toBe(false);
  });

  it('element_alloc 缺省元素按 0 上限（避免 choice_over_limit）', () => {
    const view = {
      phase: 'play',
      players: [
        {
          seat: 0,
          isYou: true,
          hand: [],
          played: [],
          energies: { water: 2, air: 2, fire: 2, earth: 2 },
        },
        {
          seat: 1,
          isYou: false,
          hand: [],
          played: [],
          energies: { water: 0, air: 0, fire: 0, earth: 0 },
        },
      ],
      pendingChoice: {
        kind: 'element_alloc',
        key: 'alloc-test',
        choosingSeat: 0,
        options: { amount: 2, maxPerElement: { water: 1 }, mode: 'take' },
      },
    } as unknown as SeasonsGameView;
    const candidates = generateCandidatesV2(view, 0);
    const allocations = candidates.flatMap((item) =>
      item.action.type === 'resolve-choice' ? [item.action.choice as Record<string, number>] : [],
    );
    expect(allocations.length).toBeGreaterThan(0);
    for (const alloc of allocations) {
      expect(alloc['water'] ?? 0).toBeLessThanOrEqual(1);
      expect(alloc['air'] ?? 0).toBe(0);
      expect(alloc['fire'] ?? 0).toBe(0);
      expect(alloc['earth'] ?? 0).toBe(0);
    }
  });

  it('draft：每张牌一个 draft-pick，key 唯一', () => {
    const state = seasons.setup(2, { pool: 'standard' }, createRng('v2-draft'));
    const view = seasons.view(state, 0, true);
    const candidates = generateCandidatesV2(view, 0);
    expect(candidates).toHaveLength(9);
    expect(new Set(candidates.map((item) => item.key)).size).toBe(candidates.length);
    expect(candidates.every((item) => item.action.type === 'draft-pick')).toBe(true);
  });

  it('organize：带 organize-reset，organize 组合不超过配额', () => {
    let state = seasons.setup(2, { pool: 'standard' }, createRng('v2-organize'));
    let seq = 0;
    while (state.phase === 'draft') {
      const actor = actorOf(state);
      if (actor === null) throw new Error('actorOf returned null');
      const view = seasons.view(state, actor, true);
      const action = generateCandidates(view, actor)[0];
      if (!action) throw new Error('no candidates');
      state = seasons.reduce(state, actor, action, { now: 0, rng: createRng(`v2-organize:${seq + 1}`) }).state;
      seq += 1;
    }
    const actor = actorOf(state);
    if (actor === null) throw new Error('actorOf returned null');
    const candidates = generateCandidatesV2(seasons.view(state, actor, true), actor);
    expect(candidates.some((item) => item.action.type === 'organize-reset')).toBe(true);
    expect(candidates.filter((item) => item.action.type === 'organize').length).toBeLessThanOrEqual(84);
    expect(candidates.length).toBeLessThanOrEqual(200);
    const all = candidates.filter((item) => item.action.type === 'organize-all');
    expect(all.length).toBeGreaterThan(0);
    const firstAction = all[0]!.action;
    expect(firstAction.type).toBe('organize-all');
    if (firstAction.type !== 'organize-all') throw new Error('expected organize-all');
    expect(firstAction.years.flat()).toHaveLength(9);
    expect(new Set(firstAction.years.flat()).size).toBe(9);
    // 同一年的 3 张 uid 是 canonical 升序；外层的年次有意义
    for (const year of firstAction.years) expect(year).toEqual([...year].sort((a, b) => a - b));
    const reduced = seasons.reduce(state, actor, firstAction, {
      now: 0,
      rng: createRng('v2-organize-all'),
    });
    expect(reduced.ok).toBe(true);
  });

  it('选骰窗口：draft-dice + 徽章 1/2/3', () => {
    const state = reachPlay('v2-dice');
    const actor = actorOf(state);
    if (actor === null) throw new Error('actorOf returned null');
    const view = seasons.view(state, actor, true) as SeasonsGameView;
    view.players[actor]!.badgesUsed = 0;
    view.players[actor]!.badgeDrawDieId = null;
    const candidates = generateCandidatesV2(view, actor);
    expect(candidates.some((item) => item.action.type === 'draft-dice')).toBe(true);
    expect(candidates.some((item) => item.action.type === 'use-badge' &&
      (item.action as { badgeType: number }).badgeType === 3)).toBe(true);
  });

  it('行动窗口：transmute / transmute-batch / end-turn', () => {
    const state = reachPlay('v2-play');
    const actor = actorOf(state);
    if (actor === null) throw new Error('actorOf returned null');
    const view = seasons.view(state, actor, true) as SeasonsGameView;
    const player = view.players[actor]!;
    player.canTransmute = true;
    player.energies.water = Math.max(2, player.energies.water);
    player.energies.air = Math.max(1, player.energies.air);
    view.turnOwner = actor;
    const candidates = generateCandidatesV2(view, actor);
    expect(candidates.some((item) => item.action.type === 'transmute')).toBe(true);
    expect(candidates.some((item) => item.action.type === 'transmute-batch')).toBe(true);
    expect(candidates.some((item) => item.action.type === 'end-turn')).toBe(true);
    expect(candidates.length).toBeLessThanOrEqual(200);
  });

  it('transmute-batch：按储备槽位补 paidSources', () => {
    const state = reachPlay('v2-batch-sources');
    const actor = actorOf(state);
    if (actor === null) throw new Error('actorOf returned null');
    const view = seasons.view(state, actor, true) as SeasonsGameView;
    const player = view.players[actor]!;
    player.canTransmute = true;
    player.energies = { water: 3, air: 0, fire: 0, earth: 0, crystal: 0 };
    for (const card of player.played) card.stored = undefined;
    view.turnOwner = actor;
    const batches = generateCandidatesV2(view, actor)
      .map((item) => item.action)
      .filter((action): action is Extract<typeof action, { type: 'transmute-batch' }> =>
        action.type === 'transmute-batch');
    const slotsOf = (target: typeof batches[number]) =>
      (target.paidSources ?? []).map((source) => source.slot);
    const single = batches.find((action) =>
      action.elements.length === 1 && action.elements[0]!.element === 'water' && action.elements[0]!.count === 1);
    const slots = batches
      .filter((action) => action.elements.length === 1 && action.elements[0]!.element === 'water' && action.elements[0]!.count === 1)
      .map((action) => slotsOf(action).join(','));
    expect(single).toBeTruthy();
    expect(slots).toEqual(expect.arrayContaining(['0', '1', '2']));
    const triple = batches.find((action) =>
      action.elements.length === 1 && action.elements[0]!.element === 'water' && action.elements[0]!.count === 3);
    expect(triple).toBeTruthy();
    expect([...(triple!.paidSources ?? [])].map((source) => source.slot).sort()).toEqual([0, 1, 2]);
    expect(batches.every((action) => action.paidSources !== undefined)).toBe(true);
  });

  it('猫头鹰：otusOffer 可生成 summon-otus', () => {
    const state = reachPlay('v2-otus');
    const actor = actorOf(state);
    if (actor === null) throw new Error('actorOf returned null');
    const view = seasons.view(state, actor, true) as SeasonsGameView;
    const player = view.players[actor]!;
    view.turnOwner = actor;
    player.otusOffer = [{ u: 9999, i: 1 }];
    player.gauge = Math.max(player.gauge, (player.played?.length ?? 0) + 1);
    const candidates = generateCandidatesV2(view, actor);
    expect(candidates.some((item) => item.action.type === 'summon-otus')).toBe(true);
  });
});
