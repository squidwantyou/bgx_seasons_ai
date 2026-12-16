import { describe, expect, it } from 'vitest';
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';
import type { SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { createRng } from '../src/rng.js';
import { actorOf } from '../src/engine/actor.js';
import { generateCandidates } from '../src/policy/candidates.js';
import { decideAction } from '../src/policy/decide.js';
import {
  DraftKnowledgeBook,
  DraftKnowledgeTracker,
  fairDraftInfo,
  type FairDraftInfo,
} from '../src/policy/draft-info.js';
import { defaultParams } from '../src/policy/params.js';
import type { DecisionContext, PolicyDecision, SeasonsPolicy } from '../src/policy/types.js';

interface DraftRun {
  states: SeasonsState[];
  viewsBySeat: SeasonsGameView[][];
}

function runDraft(seed: string, playerCount: number): DraftRun {
  let state = seasons.setup(playerCount, { pool: 'standard' }, createRng(seed));
  const states: SeasonsState[] = [];
  const viewsBySeat: SeasonsGameView[][] = Array.from({ length: playerCount }, () => []);
  let seq = 0;
  while (state.phase === 'draft') {
    states.push(state);
    for (let seat = 0; seat < playerCount; seat += 1) {
      viewsBySeat[seat]!.push(seasons.view(state, seat, true));
    }
    const actor = actorOf(state);
    if (actor === null) throw new Error('actorOf returned null in draft');
    const action = generateCandidates(seasons.view(state, actor, true), actor)[0];
    if (!action) throw new Error('no draft candidate');
    const reduced = seasons.reduce(state, actor, action, {
      now: 0,
      rng: createRng(`${seed}:${seq + 1}`),
    });
    if (!reduced.ok) throw new Error(`illegal draft action ${reduced.code}: ${reduced.message}`);
    state = reduced.state;
    seq += 1;
  }
  states.push(state);
  for (let seat = 0; seat < playerCount; seat += 1) {
    viewsBySeat[seat]!.push(seasons.view(state, seat, true));
  }
  return { states, viewsBySeat };
}

function expected2pKnown(state: SeasonsState, seat: number): { seat: number; uid: number; round: number }[] {
  const opponent = state.players.find((player) => player.seat !== seat);
  if (!opponent) return [];
  const k = Math.min(state.draftRound, 8);
  return opponent.drafted.slice(1, k).map((card, index) => ({
    seat: opponent.seat,
    uid: card.u,
    round: index + 2,
  }));
}

function oracleRemovalUids(states: SeasonsState[], seat: number): number[] {
  const playerCount = states[0]!.players.length;
  const packs = new Map<number, Set<number>>();
  const picks = new Map<number, number>();
  for (const state of states) {
    if (state.phase !== 'draft') continue;
    const me = state.players[seat]!;
    const round = state.draftRound + 1;
    const pack = new Set(me.draftHand.map((card) => card.u));
    if (me.drafted.length >= round) {
      const picked = me.drafted[round - 1];
      if (picked) pack.add(picked.u);
    }
    if (!packs.has(round)) packs.set(round, pack);
    for (let r = 1; r <= me.drafted.length; r += 1) {
      const picked = me.drafted[r - 1];
      if (picked) picks.set(r, picked.u);
    }
  }
  const removed = new Set<number>();
  for (let round = playerCount + 1; round <= 9; round += 1) {
    const prior = packs.get(round - playerCount);
    const current = packs.get(round);
    const ownPick = picks.get(round - playerCount);
    if (!prior || !current || ownPick === undefined) continue;
    for (const uid of prior) {
      if (uid !== ownPick && !current.has(uid)) removed.add(uid);
    }
  }
  return [...removed].sort((a, b) => a - b);
}

describe('轮抽可见知识 tracker', () => {
  it('2p：每轮只归属对手第 2..r-1 轮，首抽永不出现', () => {
    for (const seed of ['draft-info-2p-a', 'draft-info-2p-b']) {
      const run = runDraft(seed, 2);
      const trackers = [new DraftKnowledgeTracker(0), new DraftKnowledgeTracker(1)];
      for (let index = 0; index < run.states.length; index += 1) {
        for (let seat = 0; seat < 2; seat += 1) {
          trackers[seat]!.observe(run.viewsBySeat[seat]![index]!);
        }
        const state = run.states[index]!;
        for (let seat = 0; seat < 2; seat += 1) {
          const info = trackers[seat]!.snapshot();
          expect(info.knownDraftRemovals).toEqual([]);
          expect(info.unknownFirstPicks).toBe(1);
          expect(info.knownOpponentPicks).toEqual(expected2pKnown(state, seat));
          expect(info.knownOpponentPicks.every((entry) => entry.round >= 2)).toBe(true);
        }
      }
      const finalState = run.states[run.states.length - 1]!;
      for (let seat = 0; seat < 2; seat += 1) {
        const info = trackers[seat]!.snapshot();
        const opponent = finalState.players.find((player) => player.seat !== seat)!;
        expect(info.knownOpponentPicks.map((entry) => entry.uid)).toEqual(
          opponent.drafted.slice(1, 8).map((card) => card.u),
        );
        const firstPick = opponent.drafted[0]!.u;
        expect(info.knownOpponentPicks.some((entry) => entry.uid === firstPick)).toBe(false);
      }
    }
  });

  it('3/4p：只给不可归属的离开集合，且是真实已抽牌的可见子集', () => {
    for (const playerCount of [3, 4]) {
      const seed = `draft-info-${playerCount}p-a`;
      const run = runDraft(seed, playerCount);
      const finalState = run.states[run.states.length - 1]!;
      const trackers = Array.from({ length: playerCount }, (_, seat) => new DraftKnowledgeTracker(seat));
      const firstPicks = new Set(
        finalState.players.map((player) => player.drafted[0]?.u).filter((uid): uid is number => uid !== undefined),
      );

      for (let index = 0; index < run.states.length; index += 1) {
        for (let seat = 0; seat < playerCount; seat += 1) {
          trackers[seat]!.observe(run.viewsBySeat[seat]![index]!);
        }
        const state = run.states[index]!;
        for (let seat = 0; seat < playerCount; seat += 1) {
          const info = trackers[seat]!.snapshot();
          expect(info.knownOpponentPicks).toEqual([]);
          expect(info.unknownFirstPicks).toBe(playerCount - 1);
          expect(info.knownDraftRemovals.every((entry) => entry.attributed === false)).toBe(true);
          expect(info.knownDraftRemovals.every((entry) => entry.inferredAtRound > playerCount)).toBe(true);
          expect(info.knownDraftRemovals.every((entry) => !firstPicks.has(entry.uid))).toBe(true);
          const opponentDrafted = new Set(
            state.players
              .filter((player) => player.seat !== seat)
              .flatMap((player) => player.drafted.map((card) => card.u)),
          );
          const ownDrafted = new Set(state.players[seat]!.drafted.map((card) => card.u));
          for (const entry of info.knownDraftRemovals) {
            expect(opponentDrafted.has(entry.uid)).toBe(true);
            expect(ownDrafted.has(entry.uid)).toBe(false);
          }
        }
      }

      for (let seat = 0; seat < playerCount; seat += 1) {
        const info = trackers[seat]!.snapshot();
        expect(info.knownDraftRemovals.map((entry) => entry.uid).sort((a, b) => a - b)).toEqual(
          oracleRemovalUids(run.states, seat),
        );
        expect(info.knownDraftRemovals).toHaveLength(playerCount === 3 ? 12 : 15);
      }
    }
  });

  it('隐藏信息哨兵：对手手牌/牌库/已抽被替换不影响输出', () => {
    const run = runDraft('draft-info-sentinel', 2);
    const views = run.viewsBySeat[0]!;
    const original = new DraftKnowledgeTracker(0);
    const mutated = new DraftKnowledgeTracker(0);
    for (const source of views) {
      original.observe(source);
      const view = structuredClone(source);
      const me = view.players.find((player) => player.isYou)!;
      const sentinel = me.draftHand ?? [];
      for (const player of view.players) {
        if (player.isYou) continue;
        player.hand = sentinel;
        player.library2 = sentinel;
        player.library3 = sentinel;
        player.drafted = sentinel;
      }
      mutated.observe(view);
      expect(mutated.snapshot()).toEqual(original.snapshot());
    }
    expect(original.snapshot().knownOpponentPicks.length).toBeGreaterThan(0);
  });

  it('幂等、便捷函数与天命所归（无轮抽）', () => {
    const run = runDraft('draft-info-idempotent', 2);
    const views = run.viewsBySeat[1]!;
    const tracker = new DraftKnowledgeTracker();
    for (const view of views) {
      tracker.observe(view);
      const once = tracker.snapshot();
      tracker.observe(view);
      expect(tracker.snapshot()).toEqual(once);
    }
    const convenience = fairDraftInfo(1, views);
    expect(convenience).toEqual(tracker.snapshot());

    const fate = seasons.setup(2, { pool: 'standard', opening: 'fate' }, createRng('draft-info-fate'));
    const info = new DraftKnowledgeTracker(0).observe(seasons.view(fate, 0, true));
    expect(info.knownOpponentPicks).toEqual([]);
    expect(info.knownDraftRemovals).toEqual([]);
    expect(info.unknownFirstPicks).toBe(0);
  });

  it('同一个 tracker 不接受另一座位的视角', () => {
    const run = runDraft('draft-info-seat', 2);
    const tracker = new DraftKnowledgeTracker(0);
    // 本实现按构造座位取玩家；不同座位视角不会污染已记录包。
    for (const view of run.viewsBySeat[1]!) tracker.observe(view);
    expect(tracker.snapshot().knownOpponentPicks.every((entry) => entry.seat === 1)).toBe(true);
    expect(tracker.snapshot().knownOpponentPicks.some((entry) => entry.seat === 0)).toBe(false);
  });

  it('快照稳定排序', () => {
    const run = runDraft('draft-info-sort', 3);
    const tracker = new DraftKnowledgeTracker(0);
    for (const view of run.viewsBySeat[0]!) tracker.observe(view);
    const info: FairDraftInfo = tracker.snapshot();
    const sorted = [...info.knownDraftRemovals].sort(
      (a, b) => a.inferredAtRound - b.inferredAtRound || a.uid - b.uid,
    );
    expect(info.knownDraftRemovals).toEqual(sorted);
  });
});


describe('DraftKnowledgeBook', () => {
  it('按座位隔离 live 视图，交错的对方视图不会污染本座知识', () => {
    const { viewsBySeat } = runDraft('book-isolation', 2);
    const states = runDraft('book-isolation', 2).states;
    const book = new DraftKnowledgeBook();
    // Interleave both seats' views exactly as two A1 bots in one process would.
    for (let i = 0; i < states.length; i += 1) {
      for (let seat = 0; seat < 2; seat += 1) {
        const view = viewsBySeat[seat]![i];
        if (view) book.observe(seat, view);
      }
    }
    for (let seat = 0; seat < 2; seat += 1) {
      expect(book.info(seat)).toEqual(fairDraftInfo(seat, viewsBySeat[seat]!));
    }
    expect(book.info(0)!.knownOpponentPicks.length).toBeGreaterThan(0);
  });

  it('reset 清空后 info 返回 undefined', () => {
    const { viewsBySeat } = runDraft('book-reset', 2);
    const book = new DraftKnowledgeBook();
    book.observe(0, viewsBySeat[0]![0]!);
    expect(book.info(0)).toBeDefined();
    book.reset();
    expect(book.info(0)).toBeUndefined();
  });
});

describe('decideAction 透传 draftInfo', () => {
  it('提供 draftInfo 时策略收到同一对象；省略时为 undefined', () => {
    const { states, viewsBySeat } = runDraft('decide-forward', 2);
    const view = viewsBySeat[0]![0]!;
    const info = fairDraftInfo(0, [view]);
    const seen: (DecisionContext | undefined)[] = [];
    const policy: SeasonsPolicy = {
      id: 'capture',
      decide(_game, candidates, ctx): PolicyDecision {
        seen.push(ctx);
        const action = candidates[0];
        if (!action) throw new Error('no candidate');
        return { action, candidateIndex: 0, score: 0 };
      },
    };
    expect(states.length).toBeGreaterThan(0);
    decideAction(view, 0, { policy, params: defaultParams(), rngSeed: 'r', draftInfo: info });
    expect(seen[0]?.draftInfo).toEqual(info);

    decideAction(view, 0, { policy, params: defaultParams(), rngSeed: 'r' });
    expect(seen[1]?.draftInfo).toBeUndefined();
  });
});
