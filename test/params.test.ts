import { describe, expect, it } from 'vitest';
import { DEFAULT_WEIGHTS, defaultParams, parseParams } from '../src/policy/params.js';

describe('policy params', () => {
  it('默认权重与 SPEC §7.6 一致', () => {
    expect(DEFAULT_WEIGHTS).toMatchObject({
      cardPoints: 1.0,
      crystal: 0.8,
      energy: 0.6,
      gauge: 0.5,
      hand: 0.4,
      tempo: 0.7,
      badge: 0.3,
      risk: -0.6,
    });
  });

  it('默认参数可往返校验', () => {
    expect(parseParams(defaultParams())).toEqual(defaultParams());
  });

  it('拒绝缺少权重、未知键和越界值', () => {
    const params = defaultParams();
    expect(() => parseParams({ ...params, weights: {} })).toThrow();
    expect(() =>
      parseParams({ ...params, weights: { ...params.weights, extra: 1 } }),
    ).toThrow();
    expect(() =>
      parseParams({ ...params, weights: { ...params.weights, crystal: 100 } }),
    ).toThrow();
    expect(() => parseParams({ ...params, schema: 2 })).toThrow();
  });
});
