import { describe, expect, it } from 'vitest';
import {
  CARD_IDS,
  CARD_POOL_HASH,
  EXPECTED_GENE_COUNT,
  GENE_COUNT,
  GENE_GROUP_SPECS,
  GENE_SPECS,
  canonicalGenomeV5Object,
  defaultGenomeV5Params,
  genomeV5Id,
  makeGenomeV5,
  normalizeGenomeV5,
} from '../src/policy/schema5.js';
import {
  MACRO_FEATURES,
  MACRO_GROUPS,
  MACRO_SIDES,
  SEASON_COUNT,
} from '../src/policy/schema3.js';

function sample(): Record<string, any> {
  return JSON.parse(JSON.stringify(canonicalGenomeV5Object(defaultGenomeV5Params())));
}

describe('genome v5 registry', () => {
  it('只有 1435 个基因，分组计数之和一致且 key 唯一', () => {
    expect(GENE_COUNT).toBe(EXPECTED_GENE_COUNT);
    expect(EXPECTED_GENE_COUNT).toBe(1435);
    expect(GENE_GROUP_SPECS.reduce((sum, group) => sum + group.count, 0)).toBe(GENE_COUNT);
    expect(new Set(GENE_SPECS.map((spec) => spec.key)).size).toBe(GENE_COUNT);
    expect(CARD_IDS).toHaveLength(50);
    expect(Math.max(...CARD_IDS)).toBe(50);
  });

  it('默认 genome 补全 50 张牌、12 季、9×2×5 宏观参数与骰子权重', () => {
    const params = normalizeGenomeV5(defaultGenomeV5Params());
    expect(Object.keys(params.cardTime)).toHaveLength(50);
    expect(Object.keys(params.pairSynergy)).toHaveLength(50);
    expect(Object.keys(params.pairCounter)).toHaveLength(50);
    expect(params.timeBias).toHaveLength(SEASON_COUNT);
    for (const id of CARD_IDS) {
      expect(params.cardTime[id]).toHaveLength(12);
      expect(params.pairSynergy[id]).toHaveLength(4);
      expect(params.pairCounter[id]?.out).toHaveLength(4);
      expect(params.pairCounter[id]?.in).toHaveLength(4);
      expect(params.base.cards[id]).toEqual({ value: 0, activation: 0 });
    }
    for (const group of MACRO_GROUPS) {
      for (const side of MACRO_SIDES) {
        for (const feature of MACRO_FEATURES) {
          expect(params.macro[group][side][feature]).toBe(0);
        }
      }
    }
    expect(params.base.dice.card).toBeGreaterThan(0.8);
    expect(params.base.dice.summon + params.base.dice.summonHandBonus).toBeGreaterThan(2.2);
  });

  it('缺省字段补默认值，cardPoolHash 必须匹配', () => {
    const raw = {
      schema: 5,
      game: 'seasons',
      players: 2,
      policy: 'heuristic-v5',
      cardPoolHash: CARD_POOL_HASH,
      base: {},
    };
    const params = normalizeGenomeV5(raw);
    expect(params.base.cards[1]).toEqual({ value: 0, activation: 0 });
    expect(params.base.dice.card).toBe(1.6);
    expect(params.macro.summon_magic.self.hand).toBe(0);
    expect(() =>
      normalizeGenomeV5({ ...raw, cardPoolHash: `sha256:${'0'.repeat(64)}` }),
    ).toThrow(/卡池指纹不匹配/);
  });

  it('拒绝已删除/未知的字段', () => {
    const legacyWeight = sample();
    legacyWeight.base.weights.risk = 0;
    expect(() => normalizeGenomeV5(legacyWeight)).toThrow();

    const legacyAction = sample();
    legacyAction.base.actions.activationPresenceValue = 0;
    expect(() => normalizeGenomeV5(legacyAction)).toThrow();

    const legacyCard = sample();
    legacyCard.base.cards['1'].draft = 0;
    expect(() => normalizeGenomeV5(legacyCard)).toThrow();

    const extensionCard = sample();
    extensionCard.base.cards['51'] = { value: 0, activation: 0 };
    expect(() => normalizeGenomeV5(extensionCard)).toThrow(/不是标准池卡牌 id/);
  });

  it('拒绝越界值、未知卡牌 id 与非法 macro 键', () => {
    const outOfBounds = sample();
    outOfBounds.base.weights.crystal = 99;
    expect(() => normalizeGenomeV5(outOfBounds)).toThrow();

    const badDice = sample();
    badDice.base.dice.card = -1;
    expect(() => normalizeGenomeV5(badDice)).toThrow();

    const badCardValue = sample();
    badCardValue.base.cards['1'].value = 99;
    expect(() => normalizeGenomeV5(badCardValue)).toThrow();

    const unknownCard = sample();
    unknownCard.cardTime['999'] = Array.from({ length: 12 }, () => 0);
    expect(() => normalizeGenomeV5(unknownCard)).toThrow(/不是标准池卡牌 id/);

    const badMacro = sample();
    badMacro.macro.extra_group = {};
    expect(() => normalizeGenomeV5(badMacro)).toThrow();
  });

  it('同参数同 id，改 cards.value 或 dice 权重后 id 改变', () => {
    const left = defaultGenomeV5Params();
    const right = normalizeGenomeV5(defaultGenomeV5Params());
    expect(genomeV5Id(left)).toBe(genomeV5Id(right));
    expect(makeGenomeV5(left).id).toBe(genomeV5Id(left));

    const raw = sample();
    raw.base.cards['1'].value = 1;
    expect(genomeV5Id(normalizeGenomeV5(raw))).not.toBe(genomeV5Id(left));

    const diceRaw = sample();
    diceRaw.base.dice.card = 2;
    expect(genomeV5Id(normalizeGenomeV5(diceRaw))).not.toBe(genomeV5Id(left));
  });

  it('canonical JSON 可往返，cardPoolHash 是 sha256 格式', () => {
    const params = defaultGenomeV5Params();
    const object = canonicalGenomeV5Object(params);
    const roundtrip = normalizeGenomeV5(JSON.parse(JSON.stringify(object)));
    expect(genomeV5Id(roundtrip)).toBe(genomeV5Id(params));
    expect(CARD_POOL_HASH).toMatch(/^sha256:[0-9a-f]{64}$/);
    expect(normalizeGenomeV5(makeGenomeV5(params)).schema).toBe(5);
  });
});
