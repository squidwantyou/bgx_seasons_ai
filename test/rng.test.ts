import { describe, expect, it } from 'vitest';
import { createRng as upstreamRng } from '@bgx/game-kit/random';
import { createRng, hashSeed } from '../src/rng.js';

describe('createRng', () => {
  it('同一 seed 序列一致', () => {
    const a = createRng('seasons:123');
    const b = createRng('seasons:123');
    for (let i = 0; i < 100; i += 1) expect(a.next()).toBe(b.next());
  });

  it('与 game-kit 的 createRng 逐值一致（防止上游分叉）', () => {
    for (const seed of ['1', 'seasons', 'abc-中文', '0']) {
      const ours = createRng(seed);
      const theirs = upstreamRng(seed);
      for (let i = 0; i < 50; i += 1) expect(ours.next()).toBe(theirs.next());
    }
  });

  it('int 落在 [0, max) 且能覆盖首尾', () => {
    const rng = createRng('range');
    const seen = new Set<number>();
    for (let i = 0; i < 10_000; i += 1) {
      const value = rng.int(7);
      expect(Number.isInteger(value)).toBe(true);
      expect(value).toBeGreaterThanOrEqual(0);
      expect(value).toBeLessThan(7);
      seen.add(value);
    }
    expect(seen.size).toBe(7);
  });

  it('int 拒绝非法上界', () => {
    const rng = createRng('bad');
    expect(() => rng.int(0)).toThrow();
    expect(() => rng.int(-1)).toThrow();
    expect(() => rng.int(1.5)).toThrow();
  });

  it('shuffle 不改变元素集合且确定性', () => {
    const items = [1, 2, 3, 4, 5, 6, 7, 8];
    const a = createRng('shuffle').shuffle(items);
    const b = createRng('shuffle').shuffle(items);
    expect(a).toEqual(b);
    expect([...a].sort((x, y) => x - y)).toEqual(items);
    expect(items).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
  });

  it('hashSeed 稳定且落在 32 位无符号范围', () => {
    expect(hashSeed('abc')).toBe(hashSeed('abc'));
    expect(hashSeed('abc')).not.toBe(hashSeed('abd'));
    expect(hashSeed('abc')).toBeGreaterThanOrEqual(0);
    expect(hashSeed('abc')).toBeLessThan(2 ** 32);
  });
});
