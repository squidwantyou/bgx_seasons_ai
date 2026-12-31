/**
 * v3 → v5 热启动。
 *
 * v5 删掉了卡面静态度量组成的 EV 各项，所以把旧 EV 的全部静态部分折进
 * `cards[id].value`：
 *
 *   old EV = est.points*w.cardPoints + est.crystals*w.crystal + ...
 *            + cards[id].value + CTX
 *   new EV = cards[id].value + CTX
 *
 * 这样一来，除骰子（v5 改成软编码、默认提高抽牌与唤能）外，v5 在标准池上
 * 与迁移前的 v3 行为一致，可直接作为新结构的起点。
 */
import type { SeasonsCardView } from '@bgx/seasons/protocol/seasons';
import { estimateCard } from './features.js';
import { normalizeGenomeV3, type GenomeV3, type GenomeV3Params } from './schema3.js';
import {
  CARD_BOUNDS,
  CARD_IDS,
  DEFAULT_DICE,
  defaultGenomeV5Params,
  makeGenomeV5,
  type GenomeV5,
  type V5Dice,
} from './schema5.js';

export interface GenomeV5FromV3Options {
  readonly dice?: Partial<V5Dice>;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function clampCardValue(value: number): number {
  return clamp(value, CARD_BOUNDS.value.min, CARD_BOUNDS.value.max);
}

export function genomeV5FromV3(
  input: GenomeV3 | GenomeV3Params,
  options: GenomeV5FromV3Options = {},
): GenomeV5 {
  const source = 'params' in input ? input.params : input;
  const v3 = normalizeGenomeV3(source);
  const weights = v3.base.weights;
  const actions = v3.base.actions;
  const base = defaultGenomeV5Params();

  const cards: Record<number, { value: number; activation: number }> = {};
  for (const id of CARD_IDS) {
    const estimate = estimateCard({ i: id } as unknown as SeasonsCardView);
    const folded =
      estimate.points * weights.cardPoints +
      estimate.crystals * weights.crystal +
      estimate.energy * weights.energy +
      estimate.draw * weights.hand +
      estimate.activations * actions.activationPresenceValue +
      estimate.reserveSlots * weights.energy * actions.reserveSlotValue +
      estimate.gauge * actions.gaugeCardValue +
      (v3.base.cards[id]?.value ?? 0);
    cards[id] = {
      value: clampCardValue(folded),
      activation: v3.base.cards[id]?.activation ?? 0,
    };
  }

  const cardTime: Record<string, number[]> = {};
  const pairSynergy: Record<string, number[]> = {};
  const pairCounter: Record<string, { out: number[]; in: number[] }> = {};
  for (const id of CARD_IDS) {
    cardTime[String(id)] = [...(v3.cardTime[id] ?? [])];
    pairSynergy[String(id)] = [...(v3.pairSynergy[id] ?? [])];
    const counter = v3.pairCounter[id];
    pairCounter[String(id)] = {
      out: [...(counter?.out ?? [])],
      in: [...(counter?.in ?? [])],
    };
  }

  return makeGenomeV5({
    ...base,
    base: {
      weights: {
        crystal: weights.crystal,
        energy: weights.energy,
        gauge: weights.gauge,
        hand: weights.hand,
        tempo: weights.tempo,
        badge: weights.badge,
      },
      actions: {
        draftCostPenalty: actions.draftCostPenalty,
        summonBase: actions.summonBase,
        summonHandBonus: actions.summonHandBonus,
        summonCostPenalty: actions.summonCostPenalty,
        summonGaugePenalty: actions.summonGaugePenalty,
        activationAmountValue: actions.activationAmountValue,
        activationTempoValue: actions.activationTempoValue,
        activationCostPenalty: actions.activationCostPenalty,
        badgePenalty: actions.badgePenalty,
        badge3Base: actions.badge3Base,
        badge3UsefulBonus: actions.badge3UsefulBonus,
        endTurnBase: actions.endTurnBase,
        crystalToEnergyValue: actions.crystalToEnergyValue,
      },
      // 旧骰子的水晶分来自 weights.crystal；其余硬编码默认值在 v5 里是新的骰子基因。
      dice: { ...DEFAULT_DICE, crystals: weights.crystal, ...(options.dice ?? {}) },
      elements: { ...v3.base.elements },
      thresholds: { ...v3.base.thresholds },
      cards,
    },
    timeBias: [...v3.timeBias],
    cardTime,
    macro: v3.macro,
    pairSynergy,
    pairCounter,
  });
}
