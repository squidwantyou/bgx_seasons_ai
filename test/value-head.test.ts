import { describe, expect, it } from 'vitest';

import {
  ValueHead,
  fitValueHead,
  parseValueHeadFile,
  valueTargetForScores,
  VALUE_HEAD_VERSION,
} from '../src/training/value-head.js';
import { parseMatchOutcomeRow } from '../src/training/outcomes.js';

function random(): () => number {
  let state = 123456789;
  return () => {
    state = (state * 1103515245 + 12345) & 0x7fffffff;
    return state / 0x80000000;
  };
}

describe('value head', () => {
  it('解析并校验文件', () => {
    const file = {
      version: VALUE_HEAD_VERSION,
      inputDim: 2,
      hiddenDim: 1,
      mean: [0, 0],
      std: [1, 1],
      w1: [[1, 0]],
      b1: [0],
      w2: [1],
      b2: 0,
    };
    const parsed = parseValueHeadFile(file);
    expect(parsed.inputDim).toBe(2);
    const head = new ValueHead(parsed);
    expect(head.predict([1, 2])).toBeCloseTo(Math.tanh(1), 6);
    expect(() => parseValueHeadFile({ ...file, std: [1] })).toThrow(/std/);
    expect(() => head.predict([1])).toThrow(/维度/);
  });

  it('用 synthetic 线性关系训练并超过基线相关', () => {
    const next = random();
    const make = (n: number) => {
      const samples = [];
      for (let i = 0; i < n; i += 1) {
        const x = [next() * 2 - 1, next() * 2 - 1, next() * 2 - 1, next() * 2 - 1];
        const target = 0.7 * x[0]! - 0.4 * x[1]! + 0.2 * x[2]!;
        samples.push({ features: x, target });
      }
      return samples;
    };
    const fit = fitValueHead(make(500), make(250), {
      hiddenDim: 8,
      epochs: 30,
      batchSize: 32,
      learningRate: 0.01,
      seed: 7,
    });
    expect(fit.val.samples).toBe(250);
    expect(fit.val.corr).toBeGreaterThan(0.8);
    expect(fit.val.mse).toBeLessThan(0.3);
    expect(fit.history.length).toBe(30);
    expect(fit.bestEpoch).toBeGreaterThan(0);
  });

  it('终局目标按对手均分计算并截断', () => {
    expect(valueTargetForScores(new Map([[0, 50], [1, 10]]), 0)).toBe(1);
    expect(valueTargetForScores(new Map([[0, 10], [1, 50]]), 0)).toBe(-1);
    expect(valueTargetForScores(new Map([[0, 20], [1, 30]]), 0)).toBeCloseTo(-0.25);
    expect(() => valueTargetForScores(new Map([[0, 20]]), 0)).toThrow(/至少/);
  });
});

describe('match outcomes', () => {
  it('解析 result 并拒绝缺结果/坏座位', () => {
    const outcome = parseMatchOutcomeRow(
      'm1',
      '{"players":[{"seat":0,"score":30},{"seat":1,"score":21}],"winner":0,"draw":false}',
    );
    expect(outcome?.scores.get(0)).toBe(30);
    expect(outcome?.scores.get(1)).toBe(21);
    expect(outcome?.winner).toBe(0);
    expect(parseMatchOutcomeRow('m2', null)).toBeNull();
    expect(() =>
      parseMatchOutcomeRow('m3', '{"players":[{"seat":0,"score":1}]}'),
    ).not.toThrow();
    expect(() =>
      parseMatchOutcomeRow('m4', '{"players":[{"seat":0,"score":"x"},{"seat":1,"score":1}]}'),
    ).toThrow(/有限数字/);
  });
});
