import { describe, expect, it } from 'vitest';

import { NN_ACTION_TYPES, nnCardTable } from '../src/nn/card-table.js';
import type { NnEncodedAction, NnEncodedState } from '../src/nn/encoder.js';
import { createNnModel } from '../src/nn/model.js';
import { NnTrainer } from '../src/training/nn-trainer.js';

function syntheticState(seed: number): NnEncodedState {
  const table = nnCardTable();
  const cards = table.cards.slice(0, 4);
  const fill = (length: number, base: number): number[] =>
    Array.from({ length }, (_, i) => Math.sin(seed + base + i * 0.37) * 0.5);
  return {
    cardTokens: cards.map((card, i) => ({
      region: (['hand', 'self_played', 'draft_pack', 'otus'] as const)[i]!,
      owner: i % 3,
      cardIndex: card.cardIndex,
      known: true,
      uid: i + 1,
      static: fill(20, i * 3),
      dynamic: fill(16, i * 5 + 1),
    })),
    playerTokens: [
      { seat: 0, features: fill(16, 7) },
      { seat: 1, features: fill(16, 9) },
    ],
    globalFeatures: fill(64, 11),
    diceTokens: [{ dieId: 0, features: fill(12, 13) }],
    historyTokens: [{ features: fill(16, 15) }, { features: fill(16, 17) }],
    choiceContext: fill(16, 19),
  };
}

function syntheticActions(): NnEncodedAction[] {
  return [
    {
      type: NN_ACTION_TYPES[0] ?? 'activate',
      typeIndex: 0,
      cardRefs: [0, 2, 99],
      params: Array.from({ length: 24 }, (_, i) => (i % 5) * 0.1),
      phi: Array.from({ length: 16 }, (_, i) => (i % 3) * 0.2),
    },
    {
      type: NN_ACTION_TYPES[1] ?? 'draft',
      typeIndex: 1,
      cardRefs: [1],
      params: Array.from({ length: 24 }, (_, i) => (i % 7) * 0.05),
      phi: Array.from({ length: 16 }, (_, i) => (i % 4) * 0.1),
    },
    {
      type: NN_ACTION_TYPES[2] ?? 'play',
      typeIndex: 2,
      cardRefs: [],
      params: Array.from({ length: 24 }, (_, i) => (i % 2) * 0.3),
      phi: Array.from({ length: 16 }, (_, i) => (i % 6) * 0.05),
    },
  ];
}

function softmaxCrossEntropy(scores: Float64Array, label: number): number {
  let max = -Infinity;
  for (const score of scores) if (score > max) max = score;
  let total = 0;
  for (const score of scores) total += Math.exp(score - max);
  return -(scores[label]! - max - Math.log(total));
}

function checkGradient(
  trainer: NnTrainer,
  state: NnEncodedState,
  actions: NnEncodedAction[],
  label: number,
  parameter: string,
  index: number,
  epsilon = 1e-5,
): { numeric: number; analytic: number } {
  trainer.zeroGrad();
  trainer.lossAndGrad({ state, actions }, label);
  const analytic = trainer.params.get(parameter)!.grad[index]!;
  const data = trainer.params.get(parameter)!.data;
  const original = data[index]!;
  data[index] = original + epsilon;
  const plus = softmaxCrossEntropy(trainer.forward(state, actions).scores, label);
  data[index] = original - epsilon;
  const minus = softmaxCrossEntropy(trainer.forward(state, actions).scores, label);
  data[index] = original;
  return { numeric: (plus - minus) / (2 * epsilon), analytic };
}

describe('nn trainer', () => {
  it('forward matches createNnModel', () => {
    const trainer = new NnTrainer('nn-trainer-parity');
    const reference = createNnModel(trainer.weights());
    const state = syntheticState(1);
    const actions = syntheticActions();
    const expected = reference.forward({ state, actions }).scores;
    const actual = Array.from(trainer.forward(state, actions).scores);
    expect(actual.length).toBe(expected.length);
    for (let i = 0; i < actual.length; i += 1) {
      expect(Math.abs(actual[i]! - expected[i]!)).toBeLessThan(1e-12);
    }
  });

  it('backprop matches finite differences', () => {
    const trainer = new NnTrainer(7);
    const state = syntheticState(2);
    const actions = syntheticActions();
    const label = 1;
    const cases: [string, number][] = [
      ['card_id_emb.weight', 3],
      ['card_static_fc1.weight', 100],
      ['card_merge.weight', 200],
      ['player_fc1.weight', 10],
      ['player_fc1.weight', 40],
      ['player_fc1.weight', 1000],
      ['player_fc1.bias', 40],
      ['global_fc2.weight', 300],
      ['dice_fc1.weight', 5],
      ['history_fc2.weight', 7],
      ['choice_fc.weight', 4],
      ['layers.0.ln1.weight', 9],
      ['layers.0.ln1.bias', 9],
      ['layers.0.attn.q.weight', 120],
      ['layers.0.attn.k.weight', 130],
      ['layers.0.attn.v.weight', 140],
      ['layers.0.attn.o.weight', 55],
      ['layers.1.ffn.fc1.weight', 210],
      ['layers.1.ffn.fc2.weight', 30],
      ['layers.1.film', 40],
      ['pool.query', 17],
      ['pool.proj.weight', 150],
      ['action_fc1.weight', 77],
      ['action_fc2.weight', 88],
      ['score_type_bias', 0],
      ['score_ws.weight', 100],
      ['score_wa.weight', 44],
      ['score_mlp_fc1.weight', 500],
      ['score_mlp_fc2.weight', 12],
      ['value.fc1.weight', 20],
      ['aux_delta_fc1.weight', 20],
    ];
    for (const [parameter, index] of cases) {
      const { numeric, analytic } = checkGradient(trainer, state, actions, label, parameter, index);
      const tolerance = 1e-5 * Math.max(1, Math.abs(numeric), Math.abs(analytic));
      expect(Math.abs(numeric - analytic), `${parameter}[${index}]`).toBeLessThanOrEqual(tolerance);
    }
  });
});
