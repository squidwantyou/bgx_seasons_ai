import { describe, expect, it } from 'vitest';

import { seasons } from '@bgx/seasons/server/engine';
import { createNnModel, createRandomNnModelWeights } from '../src/nn/model.js';
import { NnPolicy } from '../src/nn/policy.js';
import { generateCandidates } from '../src/policy/candidates.js';
import { defaultParams } from '../src/policy/params.js';
import { ValueSearchPolicy } from '../src/policy/value-search.js';
import { createRng } from '../src/rng.js';
import { VALUE_HEAD_VERSION, ValueHead } from '../src/training/value-head.js';

function zeroValueHead(): ValueHead {
  return new ValueHead({
    version: VALUE_HEAD_VERSION,
    inputDim: 128,
    hiddenDim: 1,
    mean: new Array<number>(128).fill(0),
    std: new Array<number>(128).fill(1),
    w1: [new Array<number>(128).fill(0)],
    b1: [0],
    w2: [0],
    b2: 0,
  });
}

describe('ValueSearchPolicy', () => {
  it('在真实状态上用 top-K 搜索并返回合法候选', () => {
    const model = createNnModel(createRandomNnModelWeights('value-search-test'));
    const base = new NnPolicy(model);
    const policy = new ValueSearchPolicy(base, model, zeroValueHead(), { topK: 4 });
    const state = seasons.setup(2, { pool: 'standard' }, createRng('value-search-state'));
    const view = seasons.view(state, 0, true);
    const candidates = generateCandidates(view, 0);
    expect(candidates.length).toBeGreaterThan(0);
    const decision = policy.decideWithState(state, view, candidates, {
      seat: 0,
      rng: createRng('value-search-ctx'),
      params: defaultParams(),
      policyId: policy.id,
      rngSeed: 'value-search-ctx',
    });
    expect(decision.candidateIndex).toBeGreaterThanOrEqual(0);
    expect(decision.candidateIndex).toBeLessThan(candidates.length);
    expect(decision.action).toEqual(candidates[decision.candidateIndex]);
    expect(decision.reason).toContain('value-search');
  });
});
