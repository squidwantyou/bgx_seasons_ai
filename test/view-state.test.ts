import { describe, expect, it } from 'vitest';
import { seasons } from '@bgx/seasons/server/engine';
import type { SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { runA2Game } from '../src/engine/a2.js';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import { defaultGenomeV3Params } from '../src/policy/schema3.js';
import { reconstructStateFromView } from '../src/policy/view-state.js';

interface Captured {
  readonly view: SeasonsGameView;
  readonly actor: number;
}

function capturePlayView(): Captured | null {
  let captured: Captured | null = null;
  const policy = new HeuristicPolicyV3(defaultGenomeV3Params());
  for (const seed of ['view-state:a', 'view-state:b', 'view-state:c', 'view-state:d', 'view-state:e']) {
    runA2Game({
      seed,
      policy,
      computeHashes: false,
      onDecision: (trace) => {
        if (captured) return;
        const { view, actor } = trace;
        if (view.phase !== 'play' || view.pendingChoice !== null || view.turnOwner !== actor) return;
        if (!view.draftInfo || view.month < 6) return;
        captured = { view, actor };
      },
    });
    if (captured) break;
  }
  return captured;
}

function visibleUids(view: SeasonsGameView, actor: number): Set<number> {
  const uids = new Set<number>();
  for (const player of view.players) for (const card of player.played) uids.add(card.u);
  for (const card of view.players[actor]!.hand ?? []) uids.add(card.u);
  for (const card of view.players[actor]!.library2 ?? []) uids.add(card.u);
  for (const card of view.players[actor]!.library3 ?? []) uids.add(card.u);
  if (view.players[actor]!.badgeDraw) {
    for (const card of view.players[actor]!.badgeDraw!) uids.add(card.u);
  }
  return uids;
}

function opponentDraftIntelUids(view: SeasonsGameView, actor: number): number[] {
  const visible = visibleUids(view, actor);
  const uids: number[] = [];
  for (const group of view.draftInfo!.groups) {
    for (let index = 0; index < group.cards.length; index += 1) {
      const takenBy = group.seats[index];
      if (takenBy === undefined || takenBy === actor) continue;
      const card = group.cards[index]!;
      if (visible.has(card.u)) continue;
      uids.push(card.u);
    }
  }
  return uids;
}

describe('reconstructStateFromView', () => {
  const captured = capturePlayView();

  it('finds a play-phase view that carries draft intel', () => {
    expect(captured).not.toBeNull();
    expect(captured!.view.draftInfo).toBeDefined();
  });

  it('rebuilds the visible state exactly', () => {
    const { view, actor } = captured!;
    const state = reconstructStateFromView(view, actor, 'determinize:1');
    expect(state).not.toBeNull();
    const rebuilt = seasons.view(state!, actor, true);
    expect(rebuilt.phase).toBe('play');
    expect(rebuilt.month).toBe(view.month);
    expect(rebuilt.year).toBe(view.year);
    expect(rebuilt.seasonIdx).toBe(view.seasonIdx);
    expect(rebuilt.deckCount).toBe(view.deckCount);
    expect(rebuilt.discardCount).toBe(view.discardCount);
    for (const player of view.players) {
      const other = rebuilt.players[player.seat]!;
      expect(other.played.map((card) => card.u)).toEqual(player.played.map((card) => card.u));
      expect(other.energies).toEqual(player.energies);
      expect(other.crystals).toBe(player.crystals);
      expect(other.gauge).toBe(player.gauge);
      expect(other.maxEnergy).toBe(player.maxEnergy);
      expect(other.badgesUsed).toBe(player.badgesUsed);
      expect(other.handCount).toBe(player.handCount);
      expect(other.library2Count).toBe(player.library2Count);
      expect(other.library3Count).toBe(player.library3Count);
    }
    const mine = rebuilt.players[actor]!;
    expect(mine.hand?.map((card) => card.u)).toEqual(view.players[actor]!.hand!.map((card) => card.u));
    expect(mine.library2?.map((card) => card.u)).toEqual(view.players[actor]!.library2!.map((card) => card.u));
    expect(mine.library3?.map((card) => card.u)).toEqual(view.players[actor]!.library3!.map((card) => card.u));
  });

  it('places the opponent cards known from draft intel into the hidden zones', () => {
    const { view, actor } = captured!;
    const state = reconstructStateFromView(view, actor, 'determinize:2')!;
    const knownHidden = opponentDraftIntelUids(view, actor);
    expect(knownHidden.length).toBeGreaterThan(0);
    const placed = new Set<number>();
    for (const player of state.players) {
      for (const card of [...player.hand, ...player.library2, ...player.library3]) placed.add(card.u);
    }
    for (const card of [...state.deck, ...state.discard]) placed.add(card.u);
    for (const uid of knownHidden) expect(placed.has(uid)).toBe(true);
    // Most of the opponent's hidden cards should now be pinned by draft intel.
    const opponent = state.players[1 - actor]!;
    const opponentHidden = new Set(
      [...opponent.hand, ...opponent.library2, ...opponent.library3].map((card) => card.u),
    );
    const pinned = knownHidden.filter((uid) => opponentHidden.has(uid));
    expect(pinned.length).toBeGreaterThan(0);
  });

  it('keeps uids unique and base-card copies within the limit', () => {
    const { view, actor } = captured!;
    const state = reconstructStateFromView(view, actor, 'determinize:3')!;
    const uids = new Set<number>();
    const counts = new Map<number, number>();
    for (const player of state.players) {
      for (const card of [
        ...player.hand,
        ...player.library2,
        ...player.library3,
        ...player.played,
        ...(player.badgeDraw ?? []),
      ]) {
        expect(uids.has(card.u)).toBe(false);
        uids.add(card.u);
        counts.set(card.i, (counts.get(card.i) ?? 0) + 1);
      }
    }
    for (const card of [...state.deck, ...state.discard, ...(state.otusPool ?? [])]) {
      expect(uids.has(card.u)).toBe(false);
      uids.add(card.u);
      counts.set(card.i, (counts.get(card.i) ?? 0) + 1);
    }
    for (const count of counts.values()) expect(count).toBeLessThanOrEqual(2);
  });

  it('is deterministic for the same seed and still works without draft intel', () => {
    const { view, actor } = captured!;
    const a = reconstructStateFromView(view, actor, 'same');
    const b = reconstructStateFromView(view, actor, 'same');
    expect(a).not.toBeNull();
    expect(JSON.stringify(a)).toBe(JSON.stringify(b));
    const { draftInfo: _draftInfo, ...stripped } = view;
    const fallback = reconstructStateFromView(stripped, actor, 'same');
    expect(fallback).not.toBeNull();
  });
});
