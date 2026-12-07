import { describe, expect, it } from 'vitest';
import { DraftDecisionEngine } from '../src/draft/engine.js';
import { parseDraftModel, type DraftModel } from '../src/draft/model.js';

function model(scores: Record<number, number>): DraftModel {
  return parseDraftModel({
    schema: 1,
    kind: 'test',
    cardScores: Object.fromEntries(Object.entries(scores).map(([k, v]) => [k, v])),
  });
}

describe('draft decision engine', () => {
  it('picks the highest-scoring visible card and explains the ranking', () => {
    const engine = new DraftDecisionEngine(model({ 1: 1, 2: 5, 3: 3 }));
    const decision = engine.decide({ pack: [1, 2, 3], own: [], seat: 0, pickIndex: 1 });
    expect(decision.card).toBe(2);
    expect(decision.ranked.map((entry) => entry.card)).toEqual([2, 3, 1]);
  });

  it('ignores cards that are not in the pack', () => {
    const engine = new DraftDecisionEngine(model({ 1: 1, 2: 5, 3: 99 }));
    const decision = engine.decide({ pack: [1, 3], own: [], seat: 1, pickIndex: 3 });
    expect(decision.card).toBe(3);
  });

  it('breaks ties by the higher card id, deterministically', () => {
    const engine = new DraftDecisionEngine(model({ 4: 2, 7: 2 }));
    const a = engine.decide({ pack: [4, 7], own: [], seat: 0, pickIndex: 1 });
    const b = engine.decide({ pack: [4, 7], own: [], seat: 0, pickIndex: 1 });
    expect(a.card).toBe(7);
    expect(b).toEqual(a);
  });

  it('rejects an empty pack', () => {
    const engine = new DraftDecisionEngine(model({ 1: 1 }));
    expect(() => engine.decide({ pack: [], own: [], seat: 0, pickIndex: 1 })).toThrow(/empty/);
  });

  it('rejects invalid model card ids', () => {
    expect(() => parseDraftModel({ schema: 1, kind: 'test', cardScores: { abc: 1 } })).toThrow(/invalid card id/);
  });
});
