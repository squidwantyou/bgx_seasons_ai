import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';

import { CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import type { SeasonsCardView } from '@bgx/seasons/protocol/seasons';

import { estimateCard, draftValue } from '../src/policy/features.js';
import { DEFAULT_WEIGHTS } from '../src/policy/params.js';

const ELEMENTS = ['water', 'air', 'fire', 'earth'] as const;

const cards = [...CARD_BY_ID.values()]
  .map((def) => {
    const view = { i: def.id } as unknown as SeasonsCardView;
    const est = estimateCard(view);
    const cost = ELEMENTS.reduce((total, element) => total + (def.cost[element] ?? 0), 0);
    return {
      id: def.id,
      nameEn: def.nameEn,
      type: def.type,
      points: def.points,
      cost: def.cost,
      costFlexible: def.costFlexible ?? null,
      totalCost: def.costFlexible ? def.costFlexible.min : cost,
      v3Draft: Number(draftValue(view, DEFAULT_WEIGHTS).toFixed(4)),
      estimate: est,
    };
  })
  .sort((a, b) => a.id - b.id);

const out = process.argv[2] ?? 'data/bga/cards.json';
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, JSON.stringify({ count: cards.length, cards }, null, 2));
console.log(JSON.stringify({ out, count: cards.length, first: cards[0]?.id, last: cards.at(-1)?.id }));
