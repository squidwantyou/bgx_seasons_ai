import { describe, expect, it } from 'vitest';
import { DraftFlowEngine } from '../src/draft/flow.js';
import { parseDraftModel } from '../src/draft/model.js';

const model = parseDraftModel({
  schema: 1,
  kind: 'test',
  cardScores: { 1: 1, 2: 3, 3: 2, 4: 0 },
});

describe('draft flow reconstruction', () => {
  it('subtracts the opponent next pack to recover the picked card', () => {
    const engine = new DraftFlowEngine(model);
    const decision = engine.decide({
      pack: [1, 2, 3, 4],
      opponentNextPack: [2, 3, 4],
      finalDeck: [1, 2, 3, 4],
      alreadyPicked: [],
    });
    expect(decision.card).toBe(1);
    expect(decision.removed).toEqual([1]);
  });

  it('uses the final deck to disambiguate duplicate copies', () => {
    const engine = new DraftFlowEngine(model);
    const decision = engine.decide({
      pack: [1, 2, 3],
      opponentNextPack: [3],
      finalDeck: [2, 3],
      alreadyPicked: [],
    });
    expect(decision.removed).toEqual([1, 2]);
    expect(decision.card).toBe(2);
  });

  it('rejects a pack that is unchanged', () => {
    const engine = new DraftFlowEngine(model);
    expect(() => engine.decide({
      pack: [1, 2],
      opponentNextPack: [1, 2],
      finalDeck: [1],
      alreadyPicked: [],
    })).toThrow(/removed no cards/);
  });
});
