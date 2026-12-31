import { describe, expect, it } from 'vitest';
import {
  DEFAULT_PLANNER,
  canonicalGenomeV4,
  defaultGenomeV4Params,
  genomeV4FromV3,
  genomeV4Id,
  makeGenomeV4,
  normalizeGenomeV4,
} from '../src/policy/schema4.js';
import { defaultGenomeV3Params } from '../src/policy/schema3.js';

describe('genome v4 planner structure', () => {
  it('wraps a v3 prior and keeps planner defaults', () => {
    const prior = defaultGenomeV3Params();
    const genome = genomeV4FromV3(prior);
    expect(genome.params.schema).toBe(4);
    expect(genome.params.policy).toBe('planner-v4');
    expect(genome.params.planner).toEqual(DEFAULT_PLANNER);
    expect(genome.params.cardPoolHash).toBe(prior.cardPoolHash);
    expect(genomeV4Id(normalizeGenomeV4(genome.params))).toBe(genome.id);
  });

  it('changes id when only the planner changes', () => {
    const base = genomeV4FromV3(defaultGenomeV3Params());
    const other = makeGenomeV4({
      ...base.params,
      planner: { ...base.params.planner, candidateLimit: 3 },
    });
    expect(other.id).not.toBe(base.id);
    expect(canonicalGenomeV4(other.params)).not.toBe(canonicalGenomeV4(base.params));
  });

  it('fills planner defaults for older v4 files and rejects bad bounds', () => {
    const prior = defaultGenomeV3Params();
    const params = normalizeGenomeV4({
      schema: 4,
      game: 'seasons',
      players: 2,
      policy: 'planner-v4',
      cardPoolHash: prior.cardPoolHash,
      prior,
      planner: { candidateLimit: 2, marginThreshold: 1.5, playouts: 1 },
    });
    expect(params.planner.minMonth).toBe(0);
    expect(params.planner.maxMonth).toBe(35);
    expect(() =>
      normalizeGenomeV4({ ...params, planner: { ...params.planner, candidateLimit: -1 } }),
    ).toThrow();
    expect(() =>
      normalizeGenomeV4({ ...params, planner: { ...params.planner, minMonth: 1.5 } }),
    ).toThrow();
  });

  it('default v4 wraps the default v3 genome', () => {
    const params = defaultGenomeV4Params();
    const direct = genomeV4FromV3(defaultGenomeV3Params());
    expect(params.prior).toEqual(direct.params.prior);
  });
});
