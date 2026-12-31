import { describe, expect, it } from 'vitest';
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { createSeasonsBrain } from '../src/chushou/engine-entry.js';
import { runA2Game } from '../src/engine/a2.js';
import { createScoreContextV3, scoreActionV3 } from '../src/policy/features-v3.js';
import {
  createScoreContextV5,
  energyValueV5,
  scoreActionV5,
} from '../src/policy/features-v5.js';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import { HeuristicPolicyV5 } from '../src/policy/heuristic-v5.js';
import { genomeV5FromV3 } from '../src/policy/migrate-v5.js';
import {
  canonicalGenomeV3Object,
  defaultGenomeV3Params,
  makeGenomeV3,
} from '../src/policy/schema3.js';
import {
  canonicalGenomeV5Object,
  defaultGenomeV5Params,
  makeGenomeV5,
  type GenomeV5Params,
} from '../src/policy/schema5.js';
import { cardKeyOf, seasonOfMonth } from '../src/policy/scoring-common.js';

type DiceAction = Extract<SeasonsAction, { type: 'draft-dice' }>;

function mutateV5(base: GenomeV5Params, mutate: (raw: Record<string, any>) => void): GenomeV5Params {
  const raw = JSON.parse(JSON.stringify(canonicalGenomeV5Object(base))) as Record<string, any>;
  mutate(raw);
  return makeGenomeV5(raw).params;
}

interface DecisionProbe {
  readonly view: SeasonsGameView;
  readonly seat: number;
  readonly candidates: readonly SeasonsAction[];
}

function probeDice(params: GenomeV5Params): DecisionProbe {
  const policy = new HeuristicPolicyV5(params);
  const holder: { probe: DecisionProbe | null } = { probe: null };
  for (let game = 0; game < 4 && holder.probe === null; game += 1) {
    runA2Game({
      seed: `v5-dice:${game}`,
      policy,
      opponent: policy,
      maxSteps: 1000,
      computeHashes: false,
      onDecision(trace) {
        if (holder.probe) return;
        const dice = trace.candidates.filter(
          (action): action is DiceAction => action.type === 'draft-dice',
        );
        if (dice.length === 0) return;
        const has = (
          predicate: (rewards: (typeof trace.view.dice)[number]['rewards']) => boolean,
        ): boolean =>
          dice.some((action) => {
            const die = trace.view.dice[action.dieIndex];
            return die ? predicate(die.rewards) : false;
          });
        const hasCard = has((rewards) => Boolean(rewards.card));
        const hasSummon = has((rewards) => Boolean(rewards.summon));
        const noCard = has((rewards) => !rewards.card);
        const noSummon = has((rewards) => !rewards.summon);
        const hand = trace.view.players[trace.actor]?.handCount ?? 0;
        if (hasCard && noCard && hasSummon && noSummon && hand > 0) {
          holder.probe = {
            view: JSON.parse(JSON.stringify(trace.view)) as SeasonsGameView,
            seat: trace.actor,
            candidates: dice,
          };
        }
      },
    });
  }
  if (!holder.probe) throw new Error('没有找到同时含抽牌/唤能的骰子决策');
  return holder.probe;
}

function probeSummon(params: GenomeV5Params): { view: SeasonsGameView; seat: number; action: SeasonsAction } {
  const policy = new HeuristicPolicyV5(params);
  const holder: { probe: { view: SeasonsGameView; seat: number; action: SeasonsAction } | null } = {
    probe: null,
  };
  for (let game = 0; game < 4 && holder.probe === null; game += 1) {
    runA2Game({
      seed: `v5-summon:${game}`,
      policy,
      maxSteps: 1000,
      computeHashes: false,
      onDecision(trace) {
        if (holder.probe) return;
        const action = trace.candidates.find((item) => item.type === 'summon');
        if (action) {
          holder.probe = {
            view: JSON.parse(JSON.stringify(trace.view)) as SeasonsGameView,
            seat: trace.actor,
            action,
          };
        }
      },
    });
  }
  if (!holder.probe) throw new Error('没有找到召唤候选');
  return holder.probe;
}

describe('genome v5 scoring', () => {
  it('chushou engine-entry 支持 schema 5（wrapper 形式）', () => {
    const genome = makeGenomeV5(defaultGenomeV5Params());
    const brain = createSeasonsBrain({ id: genome.id, params: genome.params });
    expect(brain.genomeId).toBe(genome.id);
    expect(typeof brain.decide).toBe('function');
  });

  it('EV(c) 只有 cards[id].value + CTX(c)，且 cards.value 以 1 倍进入召唤分', () => {
    const params = defaultGenomeV5Params();
    const probe = probeSummon(params);
    const card = probe.view.players[probe.seat]?.hand?.find(
      (item) => item.u === (probe.action as Extract<SeasonsAction, { type: 'summon' }>).cardUid,
    );
    if (!card) throw new Error('召唤候选的牌不在手牌');
    const context = createScoreContextV5(probe.view, probe.seat, params);
    const id = cardKeyOf(card);
    const season = seasonOfMonth(probe.view.month);
    const expected =
      (params.base.cards[id]?.value ?? 0) +
      (params.cardTime[id]?.[season] ?? 0) +
      (params.timeBias[season] ?? 0) +
      (context.pairByCard.get(id) ?? 0);
    expect(energyValueV5(card, params, context)).toBeCloseTo(expected, 12);

    const before = scoreActionV5(probe.action, probe.view, probe.seat, params);
    const changed = mutateV5(params, (raw) => {
      raw.base.cards[String(id)].value += 5;
    });
    const after = scoreActionV5(probe.action, probe.view, probe.seat, changed);
    expect(after - before).toBeCloseTo(5, 9);
  });

  it('骰子抽牌、唤能、手牌加成权重全部走 base.dice 基因', () => {
    const params = defaultGenomeV5Params();
    const probe = probeDice(params);
    const hand = probe.view.players[probe.seat]?.handCount ?? 0;
    expect(hand).toBeGreaterThan(0);

    const baseDice = probe.candidates.map(
      (action) => (action as DiceAction).dieIndex,
    );
    const before = probe.candidates.map((action) =>
      scoreActionV5(action, probe.view, probe.seat, params),
    );

    const cardUp = mutateV5(params, (raw) => {
      raw.base.dice.card += 1;
    });
    const summonUp = mutateV5(params, (raw) => {
      raw.base.dice.summon += 1;
    });
    const handUp = mutateV5(params, (raw) => {
      raw.base.dice.summonHandBonus += 1;
    });
    for (const [index, action] of probe.candidates.entries()) {
      const die = probe.view.dice[baseDice[index] ?? -1];
      if (!die) throw new Error('骰子候选没有对应骰子');
      const afterCard = scoreActionV5(action, probe.view, probe.seat, cardUp);
      const afterSummon = scoreActionV5(action, probe.view, probe.seat, summonUp);
      const afterHand = scoreActionV5(action, probe.view, probe.seat, handUp);
      expect(afterCard - (before[index] ?? 0)).toBeCloseTo(die.rewards.card ? 1 : 0, 9);
      expect(afterSummon - (before[index] ?? 0)).toBeCloseTo(die.rewards.summon ? 1 : 0, 9);
      expect(afterHand - (before[index] ?? 0)).toBeCloseTo(
        die.rewards.summon && hand > 0 ? 1 : 0,
        9,
      );
    }
  });

  it('v3→v5 热启动：非骰子候选分数逐项不变，骰子因软编码权重改变', () => {
    const v3 = defaultGenomeV3Params();
    const v5 = genomeV5FromV3(v3).params;
    let compared = 0;
    let mismatches = 0;
    let diceCompared = 0;
    let diceChanged = 0;
    runA2Game({
      seed: 'v5-warmstart:0',
      policy: new HeuristicPolicyV3(v3),
      opponent: new HeuristicPolicyV3(v3),
      maxSteps: 1000,
      computeHashes: false,
      onDecision(trace) {
        const c3 = createScoreContextV3(trace.view, trace.actor, v3);
        const c5 = createScoreContextV5(trace.view, trace.actor, v5);
        for (const action of trace.candidates) {
          const s3 = scoreActionV3(action, trace.view, trace.actor, v3, c3);
          const s5 = scoreActionV5(action, trace.view, trace.actor, v5, c5);
          if (action.type === 'draft-dice') {
            diceCompared += 1;
            if (Math.abs(s3 - s5) > 1e-6) diceChanged += 1;
          } else {
            compared += 1;
            if (Math.abs(s3 - s5) > 1e-9) mismatches += 1;
          }
        }
      },
    });
    expect(compared).toBeGreaterThan(100);
    expect(mismatches).toBe(0);
    expect(diceCompared).toBeGreaterThan(0);
    expect(diceChanged).toBeGreaterThan(0);
  });

  it('v3→v5 迁移把旧 weights.crystal 映射到骰子水晶权重', () => {
    const raw = JSON.parse(
      JSON.stringify(canonicalGenomeV3Object(defaultGenomeV3Params())),
    ) as Record<string, any>;
    raw.base.weights.crystal = 1.25;
    const v3 = makeGenomeV3(raw).params;
    const v5 = genomeV5FromV3(v3).params;
    expect(v5.base.dice.crystals).toBeCloseTo(1.25, 12);
    expect(v5.base.dice.card).toBe(1.6);
    expect(v5.base.dice.summon).toBe(1.2);
    expect(v5.base.dice.summonHandBonus).toBe(1.8);
  });
});
