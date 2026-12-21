/**
 * 候选生成器 v2：面向神经网络的「动作级 + 参数级」枚举。
 *
 * 与 v1 的区别：
 * - 覆盖全部真实动作：summon-otus / transmute-batch / organize-reset / 选骰期徽章；
 * - choice 不再只给最小应答：card_list 枚举 keep 组合与排序、sacrifice 枚举全部单张 /
 *   巨龙骸骨三张组合、element_alloc / energy_discard / energy_swap 枚举组合；
 * - 54/68/83 的进场条件在本地实现（view 的 summonError 只覆盖费用）；
 * - 每个候选带稳定 key 与 kind，按动作类型配额，避免 summon 支付方案挤掉 end-turn。
 *
 * 只读 `SeasonsGameView`，不接触权威 state。
 */
import { CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import {
  ELEMENTS,
  type Element,
  type SeasonsAction,
  type SeasonsCardView,
  type SeasonsElementSource,
  type SeasonsGameView,
  type SeasonsPendingChoiceView,
} from '@bgx/seasons/protocol/seasons';
import { stableStringify } from './candidates.js';

export const MAX_CANDIDATES_V2 = 200;

export interface Candidate {
  action: SeasonsAction;
  /** canonical JSON，用于去重、日志和覆盖率匹配 */
  key: string;
  /** 动作类型（resolve-choice 时用 pending.kind） */
  kind: string;
  /** 本地能确认合法；false 表示依赖引擎兜底 */
  exact: boolean;
}

type UnknownRecord = Record<string, unknown>;

function isRecord(value: unknown): value is UnknownRecord {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function asNumber(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

function asCards(value: unknown): SeasonsCardView[] {
  if (!Array.isArray(value)) return [];
  return value.filter(
    (item): item is SeasonsCardView =>
      isRecord(item) && typeof item['u'] === 'number' && typeof item['i'] === 'number',
  );
}

function asElements(value: unknown): Element[] {
  if (!Array.isArray(value)) return [];
  return value.filter(
    (item): item is Element => typeof item === 'string' && ELEMENTS.includes(item as Element),
  );
}

function emptyElements(): Record<Element, number> {
  return { water: 0, air: 0, fire: 0, earth: 0 };
}

function effectiveReserve(view: SeasonsGameView, seat: number): Record<Element, number> {
  const player = view.players[seat];
  const counts = emptyElements();
  if (!player) return counts;
  for (const element of ELEMENTS) counts[element] = player.energies[element] ?? 0;
  for (const card of player.played) {
    if (!card.stored || card.lockedBy !== undefined) continue;
    const def = CARD_BY_ID.get(card.printedId ?? card.i);
    const abilities = def?.effect?.abilities ?? [];
    if (!abilities.some((ability) => ability.kind === 'reserve_slot')) continue;
    if (abilities.some((ability) => ability.kind === 'sealed_energy')) continue;
    for (const element of ELEMENTS) counts[element] += card.stored[element] ?? 0;
  }
  return counts;
}

function reserveCards(view: SeasonsGameView, seat: number): SeasonsCardView[] {
  const player = view.players[seat];
  if (!player) return [];
  return player.played.filter((card) => {
    if (card.lockedBy !== undefined) return false;
    const abilities = CARD_BY_ID.get(card.printedId ?? card.i)?.effect?.abilities ?? [];
    return abilities.some((ability) => ability.kind === 'reserve_slot') &&
      !abilities.some((ability) => ability.kind === 'sealed_energy');
  });
}

function combinations(n: number, k: number): number[][] {
  const out: number[][] = [];
  const current: number[] = [];
  const walk = (start: number): void => {
    if (current.length === k) {
      out.push([...current]);
      return;
    }
    for (let i = start; i <= n - (k - current.length); i += 1) {
      current.push(i);
      walk(i + 1);
      current.pop();
    }
  };
  walk(0);
  return out;
}

/** 把 amount 拆到 4 个元素槽；caps 为每槽上限。 */
function elementCombos(
  amount: number,
  caps: Partial<Record<Element, number>>,
  limit: number,
): Record<Element, number>[] {
  const out: Record<Element, number>[] = [];
  const current = emptyElements();
  const walk = (index: number, left: number): void => {
    if (out.length >= limit) return;
    if (index === ELEMENTS.length) {
      if (left === 0) out.push({ ...current });
      return;
    }
    const element = ELEMENTS[index] as Element;
    const max = Math.min(left, Math.max(0, Math.floor(caps[element] ?? 0)));
    for (let take = 0; take <= max; take += 1) {
      current[element] = take;
      walk(index + 1, left - take);
    }
    current[element] = 0;
  };
  walk(0, Math.max(0, Math.floor(amount)));
  return out;
}

function printedType(view: SeasonsGameView, card: SeasonsCardView): string | undefined {
  return CARD_BY_ID.get(card.printedId ?? card.i)?.type;
}

function hasElementCost(card: SeasonsCardView): boolean {
  const def = CARD_BY_ID.get(card.printedId ?? card.i);
  if (!def) return false;
  return Boolean(def.costFlexible) || ELEMENTS.some((element) => (def.cost[element] ?? 0) > 0);
}

/** 54：场上另有一张费用含元素的魔器，可被取回。 */
function canSummon54(view: SeasonsGameView, seat: number, cardUid: number): boolean {
  return (view.players[seat]?.played ?? []).some(
    (card) =>
      card.u !== cardUid &&
      printedType(view, card) === 'magic_item' &&
      hasElementCost(card),
  );
}

/** 83：手里还有别的牌可弃，或付得起对手水晶泰坦的牺牲税。 */
function canSummon83(view: SeasonsGameView, seat: number, cardUid: number): boolean {
  const me = view.players[seat];
  if (!me) return false;
  if ((me.hand ?? []).some((card) => card.u !== cardUid)) return true;
  const taxOwners = view.players
    .filter((player) => player.seat !== seat)
    .flatMap((player) => player.played.filter((card) => card.i === 92 && card.lockedBy === undefined))
    .length;
  return me.crystals >= taxOwners * 3;
}

/** 68：对手有可复制、付得起复制费用、且复制后进场条件仍成立的魔器。 */
function canSummon68(view: SeasonsGameView, seat: number): boolean {
  const me = view.players[seat];
  if (!me) return false;
  const reserve = effectiveReserve(view, seat);
  const targets = view.players
    .filter((player) => player.seat !== seat)
    .flatMap((player) => player.played.filter((card) => printedType(view, card) === 'magic_item'));
  return targets.some((target) => {
    if ((target.printedId ?? target.i) === 68) return false;
    const def = CARD_BY_ID.get(target.printedId ?? target.i);
    if (!def) return false;
    const cost = def.cost as Partial<Record<Element | 'crystal', number>>;
    const crystal = Math.max(0, Math.floor(cost.crystal ?? 0));
    const energyOk = def.costFlexible
      ? ELEMENTS.some((element) => (reserve[element] ?? 0) >= 1)
      : ELEMENTS.every((element) => (reserve[element] ?? 0) >= Math.max(0, cost[element] ?? 0));
    if (!energyOk || crystal > me.crystals) return false;
    if (def.id === 54) return canSummon54(view, seat, target.u);
    if (def.id === 83) return canSummon83(view, seat, target.u);
    return true;
  });
}

function canSummonConditional(
  view: SeasonsGameView,
  seat: number,
  card: SeasonsCardView,
): boolean {
  if (card.i === 54) return canSummon54(view, seat, card.u);
  if (card.i === 68) return canSummon68(view, seat);
  if (card.i === 83) return canSummon83(view, seat, card.u);
  return true;
}

/** 灵活费用声明：只从可见储备里选元素。 */
function flexibleDeclarations(
  view: SeasonsGameView,
  seat: number,
  min: number,
  max: number,
  maxPerType: number,
): Element[][] {
  if (maxPerType < 1) return [];
  const reserve = effectiveReserve(view, seat);
  const available = ELEMENTS.filter((element) => (reserve[element] ?? 0) > 0);
  const out: Element[][] = [];
  const upper = Math.min(max, available.length);
  for (let size = Math.max(1, min); size <= upper; size += 1) {
    for (const indices of combinations(available.length, size)) {
      out.push(indices.map((index) => available[index] as Element));
      if (out.length >= 12) return out;
    }
  }
  return out;
}

function summonVariants(
  view: SeasonsGameView,
  seat: number,
  card: SeasonsCardView,
  type: 'summon' | 'summon-otus',
): SeasonsAction[] {
  const def = CARD_BY_ID.get(card.printedId ?? card.i);
  if (!def) return [];
  const start: SeasonsAction = type === 'summon'
    ? { type: 'summon', cardUid: card.u }
    : { type: 'summon-otus', cardUid: card.u };
  const out: SeasonsAction[] = [];
  const flex = def.costFlexible;
  if (flex) {
    for (const paidElements of flexibleDeclarations(
      view,
      seat,
      flex.min,
      flex.max,
      flex.maxPerType ?? 1,
    )) {
      out.push(type === 'summon'
        ? { type: 'summon', cardUid: card.u, paidElements }
        : { type: 'summon-otus', cardUid: card.u, paidElements });
    }
    return out;
  }
  out.push(start);
  return out;
}

function summonCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  const player = view.players[seat];
  if (!player?.hand) return [];
  const out: SeasonsAction[] = [];
  for (const card of player.hand) {
    if (card.summonError !== undefined) continue;
    if (card.i === 222 || card.i === 73) continue;
    if (!canSummonConditional(view, seat, card)) continue;
    out.push(...summonVariants(view, seat, card, 'summon'));
  }
  return out;
}

function otusCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  const player = view.players[seat];
  if (!player) return [];
  const offer = player.otusOffer ?? player.otusPool ?? [];
  const out: SeasonsAction[] = [];
  for (const card of offer) {
    if (card.i === 222 || card.i === 73) continue;
    if (!canSummonConditional(view, seat, card)) continue;
    out.push(...summonVariants(view, seat, card, 'summon-otus'));
  }
  return out;
}

function activationKeys(card: SeasonsCardView): string[] {
  const def = CARD_BY_ID.get(card.printedId ?? card.i);
  const keys = (def?.effect?.abilities ?? [])
    .filter((ability) => ability.kind === 'activation_ability')
    .map((ability) => ability.key)
    .filter((key): key is string => typeof key === 'string' && key.length > 0);
  return keys.length > 0 ? keys : ['default'];
}

function activateCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  const player = view.players[seat];
  if (!player) return [];
  const out: SeasonsAction[] = [];
  for (const card of player.played) {
    const errors = card.activationErrors;
    if (errors === undefined) continue;
    for (const key of activationKeys(card)) {
      if (key in errors) continue;
      out.push(key === 'default'
        ? { type: 'activate', cardUid: card.u }
        : { type: 'activate', cardUid: card.u, abilityKey: key });
    }
  }
  return out;
}

function transmuteCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  const player = view.players[seat];
  if (!player?.canTransmute) return [];
  const reserve = effectiveReserve(view, seat);
  const out: SeasonsAction[] = [];
  for (const element of ELEMENTS) {
    if ((reserve[element] ?? 0) <= 0) continue;
    out.push({ type: 'transmute', element });
  }
  return out;
}

function sourcePool(
  view: SeasonsGameView,
  seat: number,
  element: Element,
): SeasonsElementSource[] {
  const player = view.players[seat];
  if (!player) return [];
  const out: SeasonsElementSource[] = [];
  const reserve = player.energies[element] ?? 0;
  for (let slot = 0; slot < reserve; slot += 1) out.push({ element, source: 'reserve', slot });
  for (const card of player.played) {
    if (card.lockedBy !== undefined) continue;
    const abilities = CARD_BY_ID.get(card.printedId ?? card.i)?.effect?.abilities ?? [];
    if (!abilities.some((ability) => ability.kind === 'reserve_slot')) continue;
    if (abilities.some((ability) => ability.kind === 'sealed_energy')) continue;
    const have = card.stored?.[element] ?? 0;
    for (let slot = 0; slot < have; slot += 1) {
      out.push({ element, source: 'card', cardUid: card.u, slot });
    }
  }
  return out;
}

function reserveSources(
  view: SeasonsGameView,
  seat: number,
  elements: readonly { element: Element; count: number }[],
): SeasonsElementSource[] | null {
  const out: SeasonsElementSource[] = [];
  for (const { element, count } of elements) {
    const pool = sourcePool(view, seat, element);
    if (pool.length < count) return null;
    out.push(...pool.slice(0, count));
  }
  return out;
}

function transmuteBatchCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  const player = view.players[seat];
  if (!player?.canTransmute) return [];
  const reserve = effectiveReserve(view, seat);
  const available = ELEMENTS.filter((element) => (reserve[element] ?? 0) > 0);
  const out: SeasonsAction[] = [];
  // 反馈：人类动作总会带 paidSources（来源槽位），生成器此前只发 elements，
  // 导致审计里 transmute-batch 全部只能 loose 命中。这里按可见储备逐槽展开；
  // 若某个元素凑不满可见来源（不应发生），退回不带 paidSources 的写法。
  const pushBatch = (elements: { element: Element; count: number }[]) => {
    const paidSources = reserveSources(view, seat, elements);
    out.push(paidSources
      ? { type: 'transmute-batch', elements, paidSources }
      : { type: 'transmute-batch', elements });
    // 单枚能量：人类点哪一格就是哪一格，逐槽补一个等价候选，避免审计只认 slot 0。
    if (elements.length === 1 && elements[0]?.count === 1) {
      const element = elements[0].element;
      for (const source of sourcePool(view, seat, element).slice(1, 5)) {
        out.push({ type: 'transmute-batch', elements, paidSources: [source] });
      }
    }
  };
  if (available.length >= 2) {
    const allIn = available
      .map((element) => ({ element, count: reserve[element] ?? 0 }))
      .filter((item) => item.count > 0);
    pushBatch(allIn);
    for (const item of allIn) {
      for (let down = 1; down <= 2 && item.count - down >= 1; down += 1) {
        pushBatch(allIn.map((other) => other === item ? { ...other, count: other.count - down } : other));
      }
    }
    for (let i = 0; i < allIn.length; i += 1) {
      for (let j = i + 1; j < allIn.length; j += 1) {
        if ((allIn[i]?.count ?? 0) > 1 && (allIn[j]?.count ?? 0) > 1) {
          pushBatch(allIn.map((other, index) => index === i || index === j ? { ...other, count: other.count - 1 } : other));
        }
      }
    }
  }
  for (let mask = 1; mask < (1 << available.length); mask += 1) {
    const subset = available.filter((_, index) => (mask & (1 << index)) !== 0);
    if (subset.length < 2) continue;
    const all = subset.map((element) => ({ element, count: reserve[element] ?? 0 })).filter((item) => item.count > 0);
    pushBatch(all);
    for (const item of all) {
      if (item.count > 1) {
        pushBatch(all.map((other) => other === item ? { ...other, count: other.count - 1 } : other));
      }
    }
  }
  for (const element of available) {
    const max = reserve[element] ?? 0;
    for (let count = 1; count <= max; count += 1) {
      pushBatch([{ element, count }]);
    }
  }
  if (available.length >= 2) {
    for (const pair of combinations(available.length, 2).slice(0, 12)) {
      const [a, b] = pair as [number, number];
      const ea = available[a] as Element;
      const eb = available[b] as Element;
      const ca = reserve[ea] ?? 0;
      const cb = reserve[eb] ?? 0;
      for (const [x, y] of [[ca, 1], [1, cb], [ca, cb], [1, 1]] as [number, number][]) {
        pushBatch([{ element: ea, count: x }, { element: eb, count: y }]);
      }
    }
  }
  return out;
}

const BADGE_LIMIT = 3;

function badgeCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  const player = view.players[seat];
  if (!player || player.badgesUsed >= BADGE_LIMIT) return [];
  const reserve = effectiveReserve(view, seat);
  const out: SeasonsAction[] = [];
  // 徽章 1：2 换 2。from 允许重复；to 先给 6 个高价值组合，避免 100 个排列。
  const fromPairs: [Element, Element][] = [];
  for (let i = 0; i < ELEMENTS.length; i += 1) {
    for (let j = i; j < ELEMENTS.length; j += 1) {
      const a = ELEMENTS[i] as Element;
      const b = ELEMENTS[j] as Element;
      const needA = a === b ? 2 : 1;
      const needB = a === b ? 2 : 1;
      if ((reserve[a] ?? 0) >= needA && (reserve[b] ?? 0) >= needB) {
        fromPairs.push(a === b ? [a, a] : [a, b]);
      }
    }
  }
  const toPairs: [Element, Element][] = [];
  for (let i = 0; i < ELEMENTS.length; i += 1) {
    for (let j = i; j < ELEMENTS.length; j += 1) toPairs.push([ELEMENTS[i] as Element, ELEMENTS[j] as Element]);
  }
  out.push({ type: 'use-badge', badgeType: 3 });
  if (player.canTransmute || player.transmuteBonus === 0) {
    out.push({ type: 'use-badge', badgeType: 2 });
  }
  for (const from of fromPairs) {
    for (const to of toPairs) {
      out.push({ type: 'use-badge', badgeType: 1, fromElements: from, toElements: to });
    }
  }
  return out;
}

function diceCandidates(view: SeasonsGameView): SeasonsAction[] {
  const out: SeasonsAction[] = [];
  view.dice.forEach((die, index) => {
    if (die.pickedBy === null) out.push({ type: 'draft-dice', dieIndex: index });
  });
  return out;
}

/** 组牌 beam：按牌面分 + 费用曲线做粗排，保留前 32 个。 */
function organizeCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  const player = view.players[seat];
  if (!player) return [];
  const first = player.organizeYear1 === null || player.organizeYear1 === undefined;
  const pool = first ? player.drafted : player.organizeRemaining;
  const out: SeasonsAction[] = [];
  if (!pool || pool.length < 3) return [{ type: 'organize-reset' }];
  const combos = combinations(pool.length, 3);
  const scored = combos.map((indices) => {
    const points = indices.reduce(
      (sum, index) => sum + (CARD_BY_ID.get(pool[index]?.i ?? 0)?.points ?? 0),
      0,
    );
    const uids = indices.map((index) => pool[index]?.u).filter((uid): uid is number => uid !== undefined);
    return { uids, points };
  });
  scored.sort((a, b) => b.points - a.points || a.uids.join(',').localeCompare(b.uids.join(',')));
  for (const { uids } of scored.slice(0, 84)) {
    if (uids.length !== 3) continue;
    out.push({ type: 'organize', cardUids: [uids[0] as number, uids[1] as number, uids[2] as number] });
  }
  out.push({ type: 'organize-reset' });
  out.push(...organizeAllCandidates(player));
  return out;
}

/**
 * 反馈 #155 的 `organize-all`：9 张牌分成 3×3，一次锁定。
 * 全量 1,680 种分配；人类组牌通常按轮抽顺序微调（早抽到的放前一年），
 * 所以按「年次 × 轮抽位置」排序保留前 128 个，再按 canonical key 稳定排序。
 * 同一年的 3 张牌用升序 uid 作为 canonical 形式（年内顺序无语义）。
 */
function organizeAllCandidates(
  player: SeasonsGameView['players'][number],
): SeasonsAction[] {
  if (player.organizeDone) return [];
  const cards = player.drafted ?? [];
  if (cards.length !== 9) return [];
  const uids = cards.map((card) => card.u);
  const scored: { action: SeasonsAction; score: number }[] = [];
  for (const first of combinations(9, 3)) {
    const firstSet = new Set(first);
    const rest = [0, 1, 2, 3, 4, 5, 6, 7, 8].filter((index) => !firstSet.has(index));
    // 轮抽位置越大（越晚抽到）越应该放后一年
    const firstScore = first.reduce((sum, index) => sum + index, 0);
    for (const secondPick of combinations(6, 3)) {
      const second = secondPick.map((index) => rest[index]!);
      const secondSet = new Set(second);
      const third = rest.filter((index) => !secondSet.has(index));
      const score =
        firstScore +
        second.reduce((sum, index) => sum + index, 0) * 2 +
        third.reduce((sum, index) => sum + index, 0) * 3;
      const years = [first, second, third].map((indices) =>
        indices.map((index) => uids[index]!).sort((a, b) => a - b),
      ) as [
        [number, number, number],
        [number, number, number],
        [number, number, number],
      ];
      scored.push({ action: { type: 'organize-all', years }, score });
    }
  }
  scored.sort(
    (a, b) =>
      b.score - a.score ||
      stableStringify(a.action).localeCompare(stableStringify(b.action)),
  );
  return scored.slice(0, 128).map(({ action }) => action);
}

function choiceCandidates(
  view: SeasonsGameView,
  seat: number,
  pending: SeasonsPendingChoiceView,
): SeasonsAction[] {
  const options = pending.options;
  const resolve = (choice: unknown): SeasonsAction => ({ type: 'resolve-choice', choice });
  const cards = asCards(options['cards']);
  switch (pending.kind) {
    case 'element_alloc': {
      const amount = Math.floor(asNumber(options['amount'], 0));
      const pay = options['mode'] === 'pay';
      const caps: Partial<Record<Element, number>> = {};
      const maxPerElement = isRecord(options['maxPerElement']) ? options['maxPerElement'] : null;
      const reserve = effectiveReserve(view, seat);
      for (const element of ELEMENTS) {
        // 引擎 `parseElementAlloc` 在 maxPerElement 存在时把缺省元素当 0 上限
        //（`raw > (maxPerElement[element] ?? 0)`）；候选必须按同一规则夹紧。
        const cap =
          maxPerElement === null
            ? amount
            : typeof maxPerElement[element] === 'number'
              ? (maxPerElement[element] as number)
              : 0;
        caps[element] = pay ? Math.min(cap, reserve[element] ?? 0) : cap;
      }
      if (options['then'] === 'summon_cost') {
        const cost = isRecord(options['cost']) ? options['cost'] : {};
        const feasible = elementCombos(amount, caps, 256).filter((alloc) =>
          ELEMENTS.every(
            (element) =>
              (typeof cost[element] === 'number' ? (cost[element] as number) : 0) - alloc[element] <=
              (reserve[element] ?? 0),
          ),
        );
        return feasible.slice(0, 64).map(resolve);
      }
      const pure = ELEMENTS.filter((element) => (caps[element] ?? 0) >= amount).map((element) => ({
        ...emptyElements(),
        [element]: amount,
      }));
      const uniform = emptyElements();
      let rest = amount;
      for (const element of ELEMENTS) {
        const take = Math.min(rest, Math.floor(amount / ELEMENTS.length), caps[element] ?? 0);
        uniform[element] = take;
        rest -= take;
      }
      for (const element of ELEMENTS) {
        if (rest <= 0) break;
        const room = Math.max(0, Math.min(caps[element] ?? 0, amount) - uniform[element]);
        const take = Math.min(rest, room);
        uniform[element] += take;
        rest -= take;
      }
      const balanced: Record<Element, number>[] = [];
      {
        const base = emptyElements();
        let left = amount;
        for (const element of ELEMENTS) {
          const take = Math.min(left, Math.floor(amount / ELEMENTS.length), caps[element] ?? 0);
          base[element] = take;
          left -= take;
        }
        for (const element of ELEMENTS) {
          const room = Math.max(0, Math.min(caps[element] ?? 0, amount) - base[element]);
          if (left > 0 && room >= left) balanced.push({ ...base, [element]: base[element] + left });
        }
      }
      const greedy: Record<Element, number>[] = [];
      for (let shift = 0; shift < ELEMENTS.length; shift += 1) {
        const alloc = emptyElements();
        let left = amount;
        for (let k = 0; k < ELEMENTS.length && left > 0; k += 1) {
          const element = ELEMENTS[(k + shift) % ELEMENTS.length] as Element;
          const take = Math.min(left, caps[element] ?? 0);
          alloc[element] = take;
          left -= take;
        }
        if (left === 0) greedy.push(alloc);
      }
      const pairSplits: Record<Element, number>[] = [];
      for (let i = 0; i < ELEMENTS.length; i += 1) {
        for (let j = i + 1; j < ELEMENTS.length; j += 1) {
          const a = ELEMENTS[i] as Element;
          const b = ELEMENTS[j] as Element;
          for (let x = 1; x < amount; x += 1) {
            if (x > (caps[a] ?? 0) || amount - x > (caps[b] ?? 0)) continue;
            pairSplits.push({ ...emptyElements(), [a]: x, [b]: amount - x });
          }
        }
      }
      const seen = new Set<string>();
      const combos = [...pure, uniform, ...balanced, ...pairSplits, ...greedy, ...elementCombos(amount, caps, 256)].filter((alloc) => {
        const key = ELEMENTS.map((element) => alloc[element]).join(',');
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      });
      return combos.slice(0, 200).map(resolve);
    }

    case 'element_pick': {
      const declared = asElements(options['elements']);
      const amount = Math.max(1, Math.floor(asNumber(options['amount'], 1)));
      const reserve = effectiveReserve(view, seat);
      const list = (declared.length > 0 ? declared : ELEMENTS).filter(
        (element) => (reserve[element] ?? 0) >= amount,
      );
      return list.map((element) => resolve({ element }));
    }

    case 'element_multi': {
      const raw = options['elements'];
      let elements: Element[] = [];
      if (Array.isArray(raw)) {
        elements = raw
          .map((item) => (isRecord(item) ? item['element'] : item))
          .filter((item): item is Element => typeof item === 'string' && ELEMENTS.includes(item as Element));
      }
      const reserve = effectiveReserve(view, seat);
      if (elements.length === 0) {
        elements = ELEMENTS.filter((element) => (reserve[element] ?? 0) > 0);
      }
      return [resolve(elements)];
    }

    case 'card_list': {
      const pool = cards.length > 0 ? cards : (view.players[seat]?.hand ?? []);
      if (pool.length === 0) return [];
      if (pending.key === 'time_discard') {
        const out: SeasonsAction[] = [];
        for (let size = 0; size <= pool.length; size += 1) {
          for (const indices of combinations(pool.length, size)) {
            out.push(resolve(indices.map((index) => pool[index]?.u)));
          }
        }
        return out.slice(0, 200);
      }
      const orderOnly = options['orderOnly'] === true;
      if (orderOnly) {
        if (pool.length <= 4) {
          const out: SeasonsAction[] = [];
          const walk = (prefix: number[], rest: SeasonsCardView[]): void => {
            if (rest.length === 0) {
              out.push(resolve(prefix));
              return;
            }
            rest.forEach((card, index) => {
              walk([...prefix, card.u], rest.filter((_, i) => i !== index));
            });
          };
          walk([], pool);
          return out.slice(0, 64);
        }
        return [
          resolve(pool.map((card) => card.u)),
          resolve([...pool].reverse().map((card) => card.u)),
        ];
      }
      const keep = Math.max(1, Math.floor(asNumber(options['keep'], 1)));
      const mandatory = options['mandatoryKeep'] === true;
      const combos = combinations(pool.length, Math.min(keep, pool.length));
      const out = combos.slice(0, 64).map((indices) => resolve(indices.map((index) => pool[index]?.u)));
      // 只有抽牌骰（die_draw）在非强制保留时允许空选；其他 card_list 的 keep >= 1，
      // 空列表会被引擎以 choice_card_count 拒绝（2026-12-22 强度评估 1000 局前冒烟发现）。
      if (!mandatory && pending.key === 'die_draw') out.unshift(resolve([]));
      return out;
    }

    case 'card_pick': {
      const pool = cards.length > 0 ? cards : (view.players[seat]?.played ?? []);
      const targetSeat = typeof options['seat'] === 'number' ? (options['seat'] as number) : null;
      const out = pool.map((card) => resolve({ uid: card.u }));
      if (targetSeat !== null) {
        for (const card of pool) out.push(resolve({ uid: card.u, seat: targetSeat }));
      }
      return out.slice(0, 64);
    }

    case 'multi_player_pick': {
      const magicOnly = options['purpose'] === 'return';
      const pool = cards.length > 0 ? cards : (view.players[seat]?.played ?? []);
      return pool
        .filter((card) => !magicOnly || printedType(view, card) === 'magic_item')
        .map((card) => resolve({ uid: card.u }))
        .slice(0, 32);
    }

    case 'sacrifice_cards': {
      const player = view.players[seat];
      const fromHand = options['source'] === 'hand_or_play';
      const pool = cards.length > 0
        ? cards
        : [...(fromHand ? (player?.hand ?? []) : []), ...(player?.played ?? [])];
      const excluded = typeof options['summonedUid'] === 'number' ? options['summonedUid'] : null;
      let list = pool.filter((card) => card.u !== excluded);
      if (options['then'] === 'necrotic_energy') {
        const inPlay = new Set((player?.played ?? []).map((card) => card.u));
        list = list.filter(
          (card) => printedType(view, card) === 'familiar' || (card.i === 63 && inPlay.has(card.u)),
        );
      }
      if (pending.key === 'dragon_skull' || Math.floor(asNumber(options['amount'], 0)) === 3) {
        if (list.length < 3) return [];
        return combinations(list.length, 3)
          .slice(0, 200)
          .map((indices) => resolve(indices.map((index) => list[index]?.u)));
      }
      return list.map((card) => resolve({ uid: card.u }));
    }

    case 'branch': {
      const branches = Array.isArray(options['branches']) ? options['branches'] : [];
      const ids = branches
        .filter((item): item is UnknownRecord => isRecord(item) && typeof item['id'] === 'string')
        .filter((item) => item['enabled'] !== false)
        .map((item) => String(item['id']));
      const out = ids.map((id) => resolve({ id }));
      if (pending.key === 'die_draw_bonus') {
        const player = view.players[seat];
        const dieId = options['dieId'];
        if (
          player &&
          player.badgesUsed < BADGE_LIMIT &&
          player.badgeDrawDieId === null &&
          typeof dieId === 'number'
        ) {
          out.push({ type: 'use-badge', badgeType: 4, dieId });
        }
      }
      return out;
    }

    case 'month_advance': {
      const out: SeasonsAction[] = [];
      for (const direction of ['forward', 'backward'] as const) {
        for (const steps of [1, 2, 3]) out.push(resolve({ direction, steps }));
      }
      return out;
    }

    case 'energy_discard': {
      const amount = Math.floor(asNumber(options['amount'], 0));
      const available = isRecord(options['available']) ? options['available'] : effectiveReserve(view, seat);
      const caps: Partial<Record<Element, number>> = {};
      for (const element of ELEMENTS) {
        caps[element] = typeof available[element] === 'number' ? (available[element] as number) : 0;
      }
      const pure = ELEMENTS.filter((element) => (caps[element] ?? 0) >= amount).map((element) => ({
        ...emptyElements(),
        [element]: amount,
      }));
      const uniform = emptyElements();
      let rest = amount;
      for (const element of ELEMENTS) {
        const take = Math.min(rest, Math.floor(amount / ELEMENTS.length), caps[element] ?? 0);
        uniform[element] = take;
        rest -= take;
      }
      for (const element of ELEMENTS) {
        if (rest <= 0) break;
        const room = Math.max(0, Math.min(caps[element] ?? 0, amount) - uniform[element]);
        const take = Math.min(rest, room);
        uniform[element] += take;
        rest -= take;
      }
      const balanced: Record<Element, number>[] = [];
      {
        const base = emptyElements();
        let left = amount;
        for (const element of ELEMENTS) {
          const take = Math.min(left, Math.floor(amount / ELEMENTS.length), caps[element] ?? 0);
          base[element] = take;
          left -= take;
        }
        for (const element of ELEMENTS) {
          if (left <= 0) break;
          const room = Math.max(0, Math.min(caps[element] ?? 0, amount) - base[element]);
          const take = Math.min(left, room);
          const variant = { ...base, [element]: base[element] + take };
          if (take > 0) balanced.push(variant);
          left -= take;
        }
      }
      const greedy: Record<Element, number>[] = [];
      for (let shift = 0; shift < ELEMENTS.length; shift += 1) {
        const alloc = emptyElements();
        let left = amount;
        for (let k = 0; k < ELEMENTS.length && left > 0; k += 1) {
          const element = ELEMENTS[(k + shift) % ELEMENTS.length] as Element;
          const take = Math.min(left, caps[element] ?? 0);
          alloc[element] = take;
          left -= take;
        }
        if (left === 0) greedy.push(alloc);
      }
      const pairSplits: Record<Element, number>[] = [];
      for (let i = 0; i < ELEMENTS.length; i += 1) {
        for (let j = i + 1; j < ELEMENTS.length; j += 1) {
          const a = ELEMENTS[i] as Element;
          const b = ELEMENTS[j] as Element;
          for (let x = 1; x < amount; x += 1) {
            if (x > (caps[a] ?? 0) || amount - x > (caps[b] ?? 0)) continue;
            pairSplits.push({ ...emptyElements(), [a]: x, [b]: amount - x });
          }
        }
      }
      const seen = new Set<string>();
      const combos = [...pure, uniform, ...balanced, ...pairSplits, ...greedy, ...elementCombos(amount, caps, 256)].filter((alloc) => {
        const key = ELEMENTS.map((element) => alloc[element]).join(',');
        if (seen.has(key)) return false;
        seen.add(key);
        return true;
      });
      return combos.slice(0, 200).map(resolve);
    }

    case 'energy_swap': {
      const total = Math.floor(asNumber(options['total'], view.players[seat]?.maxEnergy ?? 7));
      const current = isRecord(options['current']) ? options['current'] : effectiveReserve(view, seat);
      const incoming = isRecord(options['incoming']) ? options['incoming'] : {};
      const caps: Partial<Record<Element, number>> = {};
      for (const element of ELEMENTS) {
        const now = typeof current[element] === 'number' ? (current[element] as number) : 0;
        const add = typeof incoming[element] === 'number' ? (incoming[element] as number) : 0;
        caps[element] = now + add;
      }
      const discardAmount = Math.floor(asNumber(options['discardAmount'], 0));
      const out: SeasonsAction[] = [];
      if (discardAmount > 0) {
        for (const discard of elementCombos(discardAmount, caps, 32)) out.push(resolve({ discard }));
      }
      for (const alloc of elementCombos(total, caps, 64)) out.push(resolve(alloc));
      return out;
    }

    default:
      return [];
  }
}

const KIND_CAP: Record<string, number> = {
  'end-turn': 1,
  'draft-pick': 9,
  organize: 128,
  'organize-all': 128,
  'organize-reset': 1,
  'draft-dice': 5,
  summon: 80,
  'summon-otus': 40,
  activate: 80,
  transmute: 4,
  'transmute-batch': 64,
  'use-badge': 120,
  'resolve-choice': 200,
};

export function generateCandidatesV2(
  view: SeasonsGameView,
  seat: number,
  limit = MAX_CANDIDATES_V2,
): Candidate[] {
  if (view.phase === 'ended') return [];
  let actions: SeasonsAction[] = [];
  let kind = 'action';
  if (view.pendingChoice) {
    if (view.pendingChoice.choosingSeat !== seat) return [];
    actions = choiceCandidates(view, seat, view.pendingChoice);
    kind = view.pendingChoice.kind;
  } else if (view.phase === 'draft') {
    actions = (view.players[seat]?.draftHand ?? []).map((card) => ({ type: 'draft-pick', cardUid: card.u }));
    kind = 'draft-pick';
  } else if (view.phase === 'organize') {
    actions = organizeCandidates(view, seat);
    kind = 'organize';
  } else if (view.turnOwner === null) {
    if (view.currentPicker !== seat) return [];
    actions = [...diceCandidates(view), ...badgeCandidates(view, seat)];
    kind = 'draft-dice';
  } else if (view.turnOwner === seat) {
    actions = [
      ...summonCandidates(view, seat),
      ...otusCandidates(view, seat),
      ...activateCandidates(view, seat),
      ...transmuteCandidates(view, seat),
      ...transmuteBatchCandidates(view, seat),
      ...badgeCandidates(view, seat),
      { type: 'end-turn' },
    ];
    kind = 'action';
  } else {
    return [];
  }

  const seen = new Set<string>();
  const candidates: Candidate[] = [];
  const perKind = new Map<string, number>();
  for (const action of actions) {
    const key = stableStringify(action);
    if (seen.has(key)) continue;
    seen.add(key);
    const actionKind = action.type;
    const cap = KIND_CAP[actionKind] ?? 64;
    const used = perKind.get(actionKind) ?? 0;
    if (used >= cap) continue;
    perKind.set(actionKind, used + 1);
    candidates.push({ action, key, kind: actionKind, exact: true });
    if (candidates.length >= limit) break;
  }
  return candidates;
}

/** 兼容旧调用：只要动作列表。 */
export function generateActionsV2(view: SeasonsGameView, seat: number): SeasonsAction[] {
  return generateCandidatesV2(view, seat).map((candidate) => candidate.action);
}
