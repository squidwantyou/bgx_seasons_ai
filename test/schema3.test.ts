import { describe, expect, it } from 'vitest';
import { AppError } from '../src/errors.js';
import {
  CARD_IDS,
  CARD_POOL_HASH,
  EXPECTED_GENE_COUNT,
  GENE_COUNT,
  GENE_GROUP_SPECS,
  GENE_SPECS,
  MACRO_FEATURES,
  MACRO_GROUPS,
  SEASON_COUNT,
  canonicalGenomeV3,
  canonicalGenomeV3Object,
  defaultGenomeV3Params,
  genomeV3Id,
  makeGenomeV3,
  normalizeGenomeV3,
} from '../src/policy/schema3.js';

interface MutableGenome {
  schema: number;
  cardPoolHash: string;
  base: {
    weights: Record<string, number>;
    cards: Record<string, { value: number; draft: number; activation: number }>;
  };
  timeBias: number[];
  cardTime: Record<string, number[]>;
  macro: Record<string, unknown>;
  pairSynergy: Record<string, number[]>;
  pairCounter: Record<string, { out: number[]; in: number[] }>;
}

function sample(): MutableGenome {
  return JSON.parse(canonicalGenomeV3(defaultGenomeV3Params())) as MutableGenome;
}

describe('genome v3 registry', () => {
  it('分组计数之和为 2699，且 key 唯一', () => {
    expect(GENE_COUNT).toBe(EXPECTED_GENE_COUNT);
    expect(GENE_GROUP_SPECS.reduce((sum, group) => sum + group.count, 0)).toBe(GENE_COUNT);
    expect(new Set(GENE_SPECS.map((spec) => spec.key)).size).toBe(GENE_COUNT);
    expect(CARD_IDS).toHaveLength(95);
    expect(SEASON_COUNT).toBe(12);
  });

  it('默认 genome 补全 95 张牌、12 季、9×2×5 宏观参数', () => {
    const params = normalizeGenomeV3(defaultGenomeV3Params());
    expect(Object.keys(params.cardTime)).toHaveLength(95);
    expect(Object.keys(params.pairSynergy)).toHaveLength(95);
    expect(Object.keys(params.pairCounter)).toHaveLength(95);
    expect(params.timeBias).toHaveLength(12);
    for (const id of CARD_IDS) {
      expect(params.cardTime[id]).toHaveLength(12);
      expect(params.pairSynergy[id]).toHaveLength(4);
      expect(params.pairCounter[id]?.out).toHaveLength(4);
      expect(params.pairCounter[id]?.in).toHaveLength(4);
    }
    for (const group of MACRO_GROUPS) {
      for (const side of ['self', 'opp'] as const) {
        for (const feature of MACRO_FEATURES) {
          expect(params.macro[group][side][feature]).toBe(0);
        }
      }
    }
  });

  it('同参数同 id，改一个 cell 后 id 改变', () => {
    const left = defaultGenomeV3Params();
    const right = normalizeGenomeV3(defaultGenomeV3Params());
    expect(genomeV3Id(left)).toBe(genomeV3Id(right));
    expect(makeGenomeV3(left).id).toBe(genomeV3Id(left));

    const raw = sample();
    raw.cardTime['1']![0] = 1;
    const changed = normalizeGenomeV3(raw);
    expect(genomeV3Id(changed)).not.toBe(genomeV3Id(left));
  });

  it('缺省字段补 0，cardPoolHash 必须匹配', () => {
    const raw = {
      schema: 3,
      game: 'seasons',
      players: 2,
      policy: 'heuristic-v3',
      cardPoolHash: CARD_POOL_HASH,
      base: {},
    };
    const params = normalizeGenomeV3(raw);
    expect(params.timeBias[0]).toBe(0);
    expect(params.base.cards[1]).toEqual({ value: 0, draft: 0, activation: 0 });
    expect(params.macro.summon_magic.self.hand).toBe(0);

    expect(() => normalizeGenomeV3({ ...raw, cardPoolHash: `sha256:${'0'.repeat(64)}` })).toThrow(
      /卡池指纹不匹配/,
    );
  });

  it('拒绝未知牌 id、越界值和非法 macro 键', () => {
    const unknownCard = sample();
    unknownCard.cardTime['999'] = Array.from({ length: 12 }, () => 0);
    expect(() => normalizeGenomeV3(unknownCard)).toThrow(/不是卡池内的卡牌 id/);

    const outOfBounds = sample();
    outOfBounds.base.weights.crystal = 99;
    expect(() => normalizeGenomeV3(outOfBounds)).toThrow(AppError);

    const badMacro = sample();
    badMacro.macro.extra_group = {};
    expect(() => normalizeGenomeV3(badMacro)).toThrow();
  });

  it('canonical JSON 可往返，且 cardPoolHash 是 sha256 格式', () => {
    const params = defaultGenomeV3Params();
    const object = canonicalGenomeV3Object(params);
    const roundtrip = normalizeGenomeV3(JSON.parse(JSON.stringify(object)));
    expect(genomeV3Id(roundtrip)).toBe(genomeV3Id(params));
    expect(CARD_POOL_HASH).toMatch(/^sha256:[0-9a-f]{64}$/);
  });
});
