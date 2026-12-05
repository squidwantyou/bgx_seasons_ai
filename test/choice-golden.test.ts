import { describe, expect, it } from 'vitest';
import type {
  SeasonsCardView,
  SeasonsGameView,
  SeasonsPendingChoiceView,
  SeasonsPlayerView,
} from '@bgx/seasons/protocol/seasons';
import { generateCandidates } from '../src/policy/candidates.js';
import { UnknownChoiceError } from '../src/errors.js';

function card(u: number, i: number, extra: Partial<SeasonsCardView> = {}): SeasonsCardView {
  return { u, i, ...extra };
}

function player(): SeasonsPlayerView {
  return {
    seat: 0,
    isYou: true,
    handCount: 2,
    hand: [card(101, 1), card(102, 2)],
    played: [card(201, 30), card(202, 31)],
    libraryCount: 0,
    library2Count: 0,
    library3Count: 0,
    library2: [],
    library3: [],
    otusPool: [],
    otusOffer: null,
    energies: { water: 2, air: 1, fire: 0, earth: 1 },
    crystals: 5,
    gauge: 2,
    maxEnergy: 10,
    canTransmute: true,
    transmuteBonus: 0,
    badgesUsed: 0,
    badgeDrawDieId: null,
    badgeDraw: null,
    draftPicked: 0,
    draftHandCount: 0,
    draftHand: null,
    draftedCount: 0,
    drafted: [],
    organizeDone: true,
    organizeYear1: null,
    organizeYear2: null,
    organizeCards1: null,
    organizeCards2: null,
    organizeRemaining: [],
  } as unknown as SeasonsPlayerView;
}

function viewWith(pending: SeasonsPendingChoiceView): SeasonsGameView {
  const me = player();
  return {
    phase: 'play',
    month: 0,
    year: 1,
    seasonIdx: 0,
    season: 'spring',
    startPlayer: 0,
    currentPicker: 0,
    turnOwner: 0,
    draftRound: 0,
    draftPickedThisRound: [],
    pickedThisSeason: [],
    dice: [],
    playerCount: 2,
    players: [me, { ...player(), seat: 1, isYou: false }],
    deckCount: 30,
    discardCount: 0,
    transmuteValues: [],
    pendingChoice: pending,
    pendingQueueCount: 1,
    myTurn: true,
    result: null,
    log: [],
    otusPool: [],
    otusUsedThisRound: 0,
  } as unknown as SeasonsGameView;
}

function pending(kind: string, options: Record<string, unknown>, key = kind): SeasonsPendingChoiceView {
  return { kind, key, choosingSeat: 0, options } as unknown as SeasonsPendingChoiceView;
}

const cases: Array<[string, SeasonsPendingChoiceView]> = [
  [
    'element_alloc',
    pending('element_alloc', {
      amount: 2,
      mode: 'pay',
      maxPerElement: { water: 2, air: 1, fire: 2, earth: 1 },
    }),
  ],
  [
    'card_list',
    pending('card_list', { cards: [card(301, 12), card(302, 13)], keep: 1 }),
  ],
  [
    'card_pick',
    pending('card_pick', { cards: [card(303, 14), card(304, 15)] }),
  ],
  [
    'multi_player_pick',
    pending('multi_player_pick', { purpose: 'return', cards: [card(305, 1), card(306, 30)] }),
  ],
  ['month_advance', pending('month_advance', {})],
  ['element_pick', pending('element_pick', { elements: ['water', 'earth'], amount: 1 })],
  [
    'element_multi',
    pending('element_multi', { elements: [{ element: 'water' }, { element: 'air' }] }),
  ],
  [
    'sacrifice_cards',
    pending('sacrifice_cards', {
      amount: 3,
      source: 'hand_or_play',
      cards: [card(201, 30), card(202, 31), card(101, 1)],
    }, 'dragon_skull'),
  ],
  [
    'branch',
    pending('branch', { branches: [{ id: 'normal' }, { id: 'gauge' }, { id: 'disabled', enabled: false }] }),
  ],
  [
    'branch:steadfast_die',
    pending('branch', {
      cardUid: 64,
      branches: [
        { id: 'normal', label: '不发动本牌' },
        { id: 'gauge', label: '召唤等级 +1' },
        { id: 'energy', label: '获得 1 个能量' },
        { id: 'transmute', label: '获得晶化权' },
      ],
    }, 'steadfast_die'),
  ],
  [
    'energy_discard',
    pending('energy_discard', { amount: 2, available: { water: 1, air: 1, fire: 0, earth: 0 } }),
  ],
  [
    'energy_swap',
    pending('energy_swap', {
      total: 5,
      current: { water: 2, air: 2, fire: 0, earth: 0 },
      incoming: { fire: 2, earth: 1 },
    }),
  ],
];

describe('pendingChoice golden', () => {
  for (const [label, choice] of cases) {
    it(`${label} 有稳定候选`, () => {
      const candidates = generateCandidates(viewWith(choice), 0);
      expect(candidates.length).toBeGreaterThan(0);
      expect(candidates.length).toBeLessThanOrEqual(200);
      expect(candidates).toMatchSnapshot();
    });
  }

  it('未知 kind fail closed', () => {
    expect(() => generateCandidates(viewWith(pending('future_kind', {})), 0)).toThrow(
      UnknownChoiceError,
    );
  });
});
