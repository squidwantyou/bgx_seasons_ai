/**
 * view-only 候选生成器。
 *
 * 输入只有 `SeasonsGameView`（引擎已按座位裁剪），不接触权威 state。
 * 输出顺序稳定：canonical JSON 排序 + 去重 + 上限 200。
 * P1 覆盖：轮抽、组牌、选骰、结束回合、11 种 pendingChoice 的最小合法应答。
 */
import { CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import {
  ELEMENTS,
  type ChoiceValue,
  type Element,
  type SeasonsAction,
  type SeasonsCardView,
  type SeasonsElementSource,
  type SeasonsGameView,
  type SeasonsPendingChoiceView,
} from '@bgx/seasons/protocol/seasons';
import { AppError, UnknownChoiceError } from '../errors.js';

export const MAX_CANDIDATES = 200;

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
  return value.filter((item): item is Element => typeof item === 'string' && ELEMENTS.includes(item as Element));
}

/** 键排序后的 JSON，用于稳定排序与去重。 */
export function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null';
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  const record = value as UnknownRecord;
  const entries = Object.entries(record)
    .filter(([, item]) => item !== undefined)
    .sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${entries.map(([key, item]) => `${JSON.stringify(key)}:${stableStringify(item)}`).join(',')}}`;
}

function dedupeAndSort(actions: SeasonsAction[]): SeasonsAction[] {
  const seen = new Set<string>();
  const unique: SeasonsAction[] = [];
  for (const action of actions) {
    const key = stableStringify(action);
    if (seen.has(key)) continue;
    seen.add(key);
    unique.push(action);
  }
  unique.sort((a, b) => {
    const left = stableStringify(a);
    const right = stableStringify(b);
    return left < right ? -1 : left > right ? 1 : 0;
  });
  return unique.slice(0, MAX_CANDIDATES);
}

function resolveChoice(choice: unknown): SeasonsAction {
  return { type: 'resolve-choice', choice: choice as ChoiceValue };
}

function emptyAllocation(): Record<Element, number> {
  return { water: 0, air: 0, fire: 0, earth: 0 };
}

/**
 * 按固定元素顺序凑出 total 个能量。
 * caps 为每种元素的上限；凑不满返回 null（宁可不生成，也不发非法动作）。
 */
function allocate(
  total: number,
  caps: Partial<Record<Element, number>>,
): Record<Element, number> | null {
  if (!Number.isInteger(total) || total < 0) return null;
  const allocation = emptyAllocation();
  let left = total;
  for (const element of ELEMENTS) {
    const cap = Math.max(0, Math.floor(caps[element] ?? 0));
    const take = Math.min(left, cap);
    allocation[element] = take;
    left -= take;
  }
  return left === 0 ? allocation : null;
}

function enumerateAllocations(
  amount: number,
  caps: Partial<Record<Element, number>>,
): Record<Element, number>[] {
  const out: Record<Element, number>[] = [];
  const current = emptyAllocation();
  const walk = (index: number, left: number): void => {
    if (index === ELEMENTS.length) {
      if (left === 0) out.push({ ...current });
      return;
    }
    const element = ELEMENTS[index] as Element;
    const max = Math.min(left, Math.max(0, caps[element] ?? 0));
    for (let take = 0; take <= max; take += 1) {
      current[element] = take;
      walk(index + 1, left - take);
    }
    current[element] = 0;
  };
  walk(0, amount);
  return out;
}

/**
 * 有效储备 = 储备区 + 视为储备的卡（附魔魔典等 reserve_slot）上的能量。
 * 与引擎 reserveElementCount 同义；view 里 energies 只含储备区。
 */
function effectiveReserve(view: SeasonsGameView, seat: number): Record<Element, number> {
  const player = view.players[seat];
  const counts: Record<Element, number> = { water: 0, air: 0, fire: 0, earth: 0 };
  if (!player) return counts;
  for (const element of ELEMENTS) counts[element] = player.energies[element] ?? 0;
  for (const card of player.played) {
    if (!card.stored || card.lockedBy !== undefined) continue;
    const def = CARD_BY_ID.get(card.printedId ?? card.i);
    if (!def) continue;
    const abilities = def.effect?.abilities ?? [];
    if (!abilities.some((ability) => ability.kind === 'reserve_slot')) continue;
    if (abilities.some((ability) => ability.kind === 'sealed_energy')) continue;
    for (const element of ELEMENTS) counts[element] += card.stored[element] ?? 0;
  }
  return counts;
}

/** 用有效储备作为支付上限。 */
function reserveCaps(view: SeasonsGameView, seat: number): Partial<Record<Element, number>> {
  return effectiveReserve(view, seat);
}

function allocationCap(
  options: UnknownRecord,
  fallback: Partial<Record<Element, number>>,
): Partial<Record<Element, number>> {
  const max = options['maxPerElement'];
  if (!isRecord(max)) return fallback;
  const caps: Partial<Record<Element, number>> = {};
  for (const element of ELEMENTS) {
    const value = max[element];
    if (typeof value === 'number') caps[element] = value;
  }
  return caps;
}

function choiceCandidates(
  view: SeasonsGameView,
  seat: number,
  pending: SeasonsPendingChoiceView,
): SeasonsAction[] {
  const options = pending.options;
  switch (pending.kind) {
    case 'element_alloc': {
      const amount = Math.floor(asNumber(options['amount'], 0));
      const payMode = options['mode'] === 'pay';
      const caps = allocationCap(options, payMode ? reserveCaps(view, seat) : {});
      if (payMode) {
        // 支付型分配只能从真实可支付的储备里挑，否则后续扣费会 cant_afford。
        const reserve = reserveCaps(view, seat);
        for (const element of ELEMENTS) {
          caps[element] = Math.min(caps[element] ?? amount, reserve[element] ?? 0);
        }
      } else {
        for (const element of ELEMENTS) {
          if (caps[element] === undefined) caps[element] = amount;
        }
      }
      if (options['then'] === 'summon_cost') {
        // 减费必须让「减完的剩余费用」真的付得起，不能只看单个元素够不够。
        const base = isRecord(options['cost']) ? options['cost'] : {};
        const reserve = reserveCaps(view, seat);
        const reductionCaps: Partial<Record<Element, number>> = {};
        for (const element of ELEMENTS) {
          reductionCaps[element] = Math.min(
            caps[element] ?? amount,
            typeof base[element] === 'number' ? base[element] : 0,
          );
        }
        const feasible = enumerateAllocations(amount, reductionCaps)
          .filter((alloc) =>
            ELEMENTS.every(
              (element) =>
                (typeof base[element] === 'number' ? base[element] : 0) - alloc[element] <=
                (reserve[element] ?? 0),
            ),
          )
          .slice(0, 20);
        if (feasible.length === 0) {
          throw new AppError('ERR_NO_CANDIDATES', 'element_alloc 减费后仍付不起', {
            key: pending.key,
            amount,
            cost: base,
            reserve,
          });
        }
        return feasible.map((alloc) => resolveChoice(alloc));
      }
      const allocation = allocate(amount, caps);
      if (!allocation) {
        throw new AppError('ERR_NO_CANDIDATES', 'element_alloc 无法凑出合法分配', {
          key: pending.key,
          amount,
          caps,
        });
      }
      return [resolveChoice(allocation)];
    }

    case 'card_list': {
      const cards = asCards(options['cards']);
      if (cards.length === 0) {
        throw new AppError('ERR_NO_CANDIDATES', 'card_list 缺少可选牌', { key: pending.key });
      }
      if (options['orderOnly'] === true) {
        return [resolveChoice(cards.map((card) => card.u))];
      }
      const keep = Math.max(1, Math.floor(asNumber(options['keep'], 1)));
      const picked = cards.slice(0, keep);
      if (picked.length < keep) {
        throw new AppError('ERR_NO_CANDIDATES', 'card_list 候选牌不足 keep 数量', {
          key: pending.key,
          cards: cards.length,
          keep,
        });
      }
      return [resolveChoice(picked.map((card) => card.u))];
    }

    case 'card_pick': {
      const cards = asCards(options['cards']);
      if (cards.length > 0) {
        return cards.slice(0, 20).map((card) => resolveChoice({ uid: card.u }));
      }
      const played = view.players[seat]?.played ?? [];
      if (played.length > 0) {
        return played.slice(0, 20).map((card) => resolveChoice({ uid: card.u }));
      }
      throw new AppError('ERR_NO_CANDIDATES', 'card_pick 没有可选的牌', { key: pending.key });
    }

    case 'multi_player_pick': {
      const purpose = options['purpose'];
      const magicOnly = purpose === 'return';
      const isMagic = (card: SeasonsCardView): boolean =>
        CARD_BY_ID.get(card.printedId ?? card.i)?.type === 'magic_item';
      const cards = asCards(options['cards']);
      const source = cards.length > 0 ? cards : (view.players[seat]?.played ?? []);
      const uids = source.filter((card) => !magicOnly || isMagic(card)).map((card) => card.u);
      if (uids.length === 0) {
        throw new AppError('ERR_NO_CANDIDATES', 'multi_player_pick 没有可选目标', {
          key: pending.key,
        });
      }
      return uids.slice(0, 20).map((uid) => resolveChoice({ uid }));
    }

    case 'month_advance': {
      return [1, 2, 3].map((steps) => resolveChoice({ direction: 'forward', steps }));
    }

    case 'element_pick': {
      const declared = asElements(options['elements']);
      const amount = Math.max(1, Math.floor(asNumber(options['amount'], 1)));
      const reserve = effectiveReserve(view, seat);
      const payable = (element: Element): boolean => (reserve[element] ?? 0) >= amount;
      const remaining = ELEMENTS.filter(payable);
      const elements = declared.length > 0 ? declared.filter(payable) : remaining;
      if (elements.length === 0) {
        throw new AppError('ERR_NO_CANDIDATES', 'element_pick 没有可支付元素', { key: pending.key });
      }
      return elements.map((element) => resolveChoice({ element }));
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
      if (elements.length === 0 || elements.some((element) => (reserve[element] ?? 0) <= 0)) {
        throw new AppError('ERR_NO_CANDIDATES', 'element_multi 有元素付不起', {
          key: pending.key,
          elements,
          reserve,
        });
      }
      return [resolveChoice(elements)];
    }

    case 'sacrifice_cards': {
      const player = view.players[seat];
      const cards = asCards(options['cards']);
      const fromHand = options['source'] === 'hand_or_play';
      const played = player?.played ?? [];
      const hand = fromHand ? (player?.hand ?? []) : [];
      const excludedUid = typeof options['summonedUid'] === 'number' ? options['summonedUid'] : null;
      let pool = (cards.length > 0 ? cards : [...hand, ...played]).filter(
        (card) => card.u !== excludedUid,
      );
      if (options['then'] === 'necrotic_energy') {
        // 噬魂匕首：手牌/场上的随从，或场上可代替的泽拉神盾。
        const inPlay = new Set(played.map((card) => card.u));
        pool = pool.filter(
          (card) => printedType(view, card) === 'familiar' || (card.i === 63 && inPlay.has(card.u)),
        );
      }
      if (pending.key === 'dragon_skull') {
        if (pool.length < 3) throw new AppError('ERR_NO_CANDIDATES', '巨龙骸骨需要 3 张场牌');
        return [
          resolveChoice([pool[0]?.u, pool[1]?.u, pool[2]?.u]),
          resolveChoice({ uids: [pool[0]?.u, pool[1]?.u, pool[2]?.u] }),
        ];
      }
      const uid = pool[0]?.u;
      if (uid === undefined) {
        throw new AppError('ERR_NO_CANDIDATES', 'sacrifice_cards 没有可牺牲的牌', {
          key: pending.key,
        });
      }
      return [resolveChoice({ uid })];
    }

    case 'branch': {
      const branches = Array.isArray(options['branches']) ? options['branches'] : [];
      const ids = branches
        .filter((item): item is UnknownRecord => isRecord(item) && typeof item['id'] === 'string')
        .filter((item) => item['enabled'] !== false)
        .map((item) => String(item['id']));
      if (ids.length === 0) {
        throw new UnknownChoiceError('branch 没有可用选项', { key: pending.key });
      }
      const actions = ids.slice(0, 20).map((id) => resolveChoice({ id }));
      // 抽牌骰的「用徽章摸 2 选 1」不走 resolve-choice，而是直接 use-badge。
      if (pending.key === 'die_draw_bonus') {
        const player = view.players[seat];
        const dieId = options['dieId'];
        if (
          player &&
          player.badgesUsed < BADGE_LIMIT &&
          player.badgeDrawDieId === null &&
          typeof dieId === 'number'
        ) {
          actions.push({ type: 'use-badge', badgeType: 4, dieId });
        }
      }
      return actions;
    }

    case 'energy_discard': {
      const amount = Math.floor(asNumber(options['amount'], 0));
      const available = options['available'];
      const caps = isRecord(available)
        ? Object.fromEntries(
            ELEMENTS.map((element) => [
              element,
              typeof available[element] === 'number' ? available[element] : 0,
            ]),
          )
        : reserveCaps(view, seat);
      const allocation = allocate(amount, caps);
      if (!allocation) {
        throw new AppError('ERR_NO_CANDIDATES', 'energy_discard 无法凑出弃置数量', {
          key: pending.key,
          amount,
          caps,
        });
      }
      return [resolveChoice(allocation)];
    }

    case 'energy_swap': {
      const total = Math.floor(asNumber(options['total'], view.players[seat]?.maxEnergy ?? 0));
      const current = isRecord(options['current']) ? options['current'] : reserveCaps(view, seat);
      const incoming = isRecord(options['incoming']) ? options['incoming'] : {};
      const caps: Partial<Record<Element, number>> = {};
      for (const element of ELEMENTS) {
        const now = typeof current[element] === 'number' ? current[element] : 0;
        const add = typeof incoming[element] === 'number' ? incoming[element] : 0;
        caps[element] = now + add;
      }
      const keep = allocate(total, caps);
      if (!keep) {
        throw new AppError('ERR_NO_CANDIDATES', 'energy_swap 无法保留合法数量', {
          key: pending.key,
          total,
          caps,
        });
      }
      return [resolveChoice(keep)];
    }

    default:
      throw new UnknownChoiceError(`未知的 pendingChoice kind：${pending.kind}`, {
        kind: pending.kind,
        key: pending.key,
      });
  }
}

function draftCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  const hand = view.players[seat]?.draftHand;
  if (hand === null || hand === undefined || hand.length === 0) {
    throw new AppError('ERR_NO_CANDIDATES', '轮抽手牌为空', { seat, phase: view.phase });
  }
  return hand.map((card) => ({ type: 'draft-pick', cardUid: card.u }));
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

function organizeCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  const player = view.players[seat];
  if (!player) throw new AppError('ERR_NO_CANDIDATES', '座位不存在', { seat });
  const first = player.organizeYear1 === null || player.organizeYear1 === undefined;
  const pool = first ? player.drafted : player.organizeRemaining;
  if (pool === null || pool === undefined || pool.length < 3) {
    throw new AppError('ERR_NO_CANDIDATES', '组牌候选不足 3 张', {
      seat,
      first,
      pool: pool?.length ?? null,
    });
  }
  let combos = combinations(pool.length, 3);
  if (combos.length > MAX_CANDIDATES) {
    // SPEC §7.4：超限时按牌面分预筛，再按 uid 稳定排序
    const scored = combos.map((indices) => {
      const points = indices.reduce((sum, index) => {
        const card = pool[index];
        return sum + (card ? (CARD_BY_ID.get(card.i)?.points ?? 0) : 0);
      }, 0);
      return { indices, points };
    });
    scored.sort((a, b) => b.points - a.points);
    combos = scored.slice(0, MAX_CANDIDATES).map((item) => item.indices);
  }
  return combos.map((indices): SeasonsAction => {
    const a = pool[indices[0] as number]?.u;
    const b = pool[indices[1] as number]?.u;
    const c = pool[indices[2] as number]?.u;
    if (a === undefined || b === undefined || c === undefined) {
      throw new AppError('ERR_NO_CANDIDATES', '组牌组合越界', { seat, indices });
    }
    return { type: 'organize', cardUids: [a, b, c] };
  });
}

/**
 * 有隐藏进场条件的牌（54 取回魔器、68 渡鸦复制、83 献祭）：view 里的
 * summonError 不覆盖这些条件，P2 先保守跳过，避免发出注定失败的动作。
 * TODO(P3)：按 view.played/hand + 卡表完整复刻 summonEntryError。
 */
const NON_HAND_SUMMON_CARDS = new Set([222, 73]);

function printedType(view: SeasonsGameView, card: SeasonsCardView): string | undefined {
  return CARD_BY_ID.get(card.printedId ?? card.i)?.type;
}

function hasElementCost(card: SeasonsCardView): boolean {
  const def = CARD_BY_ID.get(card.printedId ?? card.i);
  if (!def) return false;
  return Boolean(def.costFlexible) || ELEMENTS.some((element) => (def.cost[element] ?? 0) > 0);
}

/** 54 取回魔器：需要自己场上另有一张费用含元素的魔器。 */
function canSummon54(view: SeasonsGameView, seat: number): boolean {
  return (view.players[seat]?.played ?? []).some(
    (card) => printedType(view, card) === 'magic_item' && hasElementCost(card),
  );
}

/** 68 渡鸦复制：需要对手场上有付得起复制费用、且进场条件满足的魔器。 */
function canSummon68(view: SeasonsGameView, seat: number): boolean {
  const me = view.players[seat];
  if (!me) return false;
  const opponents = view.players.filter((player) => player.seat !== seat);
  const targets = opponents.flatMap((player) =>
    player.played.filter((card) => printedType(view, card) === 'magic_item'),
  );
  return targets.some((target) => {
    if ((target.printedId ?? target.i) === 68) return false;
    const def = CARD_BY_ID.get(target.printedId ?? target.i);
    if (!def) return false;
    const reserve = effectiveReserve(view, seat);
    const affordable = def.costFlexible
      ? def.costFlexible.min <= 1 &&
        ELEMENTS.some((element) => reserve[element] >= (def.costFlexible?.maxPerType ?? 1))
      : ELEMENTS.every((element) => (def.cost[element] ?? 0) <= reserve[element]);
    if (!affordable || (def.cost.crystal ?? 0) > me.crystals) return false;
    if (def.id === 54) return canSummon54(view, seat);
    if (def.id === 83) return canSummon83(view, seat);
    return true;
  });
}

/** 83 献祭：手里还有别的牌可弃，或付得起对手水晶泰坦的牺牲税。 */
function canSummon83(view: SeasonsGameView, seat: number): boolean {
  const me = view.players[seat];
  if (!me) return false;
  if ((me.hand?.length ?? 0) > 1) return true;
  const taxOwners = view.players
    .filter((player) => player.seat !== seat)
    .flatMap((player) => player.played.filter((card) => card.i === 92 && card.lockedBy === undefined))
    .length;
  return me.crystals >= taxOwners * 3;
}

function canSummonConditional(view: SeasonsGameView, seat: number, card: SeasonsCardView): boolean {
  if (card.i === 54) return canSummon54(view, seat);
  if (card.i === 68) return canSummon68(view, seat);
  if (card.i === 83) return canSummon83(view, seat);
  return true;
}

/** 场上可作能量来源的牌（未被封印、未锁定、有 reserve_slot）。 */
function reserveCards(view: SeasonsGameView, seat: number): SeasonsCardView[] {
  const player = view.players[seat];
  if (!player) return [];
  return player.played.filter((card) => {
    if (card.lockedBy !== undefined) return false;
    const def = CARD_BY_ID.get(card.printedId ?? card.i);
    const abilities = def?.effect?.abilities ?? [];
    return abilities.some((ability) => ability.kind === 'reserve_slot') &&
      !abilities.some((ability) => ability.kind === 'sealed_energy');
  });
}

/**
 * 为固定元素费用构造 paidSources 支付计划：先用卡上能量，再用储备区。
 * 只有计划真的用到了卡上能量才返回；否则返回 null（默认支付即可）。
 */
function paymentSources(
  view: SeasonsGameView,
  seat: number,
  cost: Partial<Record<Element, number>>,
): SeasonsElementSource[] | null {
  const player = view.players[seat];
  if (!player) return null;
  const plan: SeasonsElementSource[] = [];
  let usedCard = false;
  for (const element of ELEMENTS) {
    let need = Math.max(0, Math.floor(cost[element] ?? 0));
    if (need === 0) continue;
    for (const card of reserveCards(view, seat)) {
      if (need === 0) break;
      const stored = Math.max(0, Math.floor(card.stored?.[element] ?? 0));
      const take = Math.min(need, stored);
      for (let slot = 0; slot < take; slot += 1) {
        plan.push({ element, source: 'card', cardUid: card.u, slot });
      }
      if (take > 0) usedCard = true;
      need -= take;
    }
    const reserve = Math.max(0, Math.floor(player.energies[element] ?? 0));
    const take = Math.min(need, reserve);
    for (let slot = 0; slot < take; slot += 1) plan.push({ element, source: 'reserve', slot });
    need -= take;
    if (need > 0) return null;
  }
  return usedCard ? plan : null;
}

/** 按 min–max 种不同元素声明灵活费用；只用 view 可见的储备能量。 */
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

function summonCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  const player = view.players[seat];
  if (!player?.hand) return [];
  const out: SeasonsAction[] = [];
  for (const card of player.hand) {
    if (card.summonError !== undefined) continue;
    if (NON_HAND_SUMMON_CARDS.has(card.i)) continue;
    if (!canSummonConditional(view, seat, card)) continue;
    const def = CARD_BY_ID.get(card.i);
    if (!def) continue;
    const flex = def.costFlexible;
    if (!flex) {
      out.push({ type: 'summon', cardUid: card.u });
      continue;
    }
    for (const paidElements of flexibleDeclarations(
      view,
      seat,
      flex.min,
      flex.max,
      flex.maxPerType ?? 1,
    )) {
      out.push({ type: 'summon', cardUid: card.u, paidElements });
    }
  }
  return out;
}

/** 一张场牌的激活能力 key；无 key 的用 default（发动作时省略 abilityKey）。 */
function activationKeys(card: SeasonsCardView): string[] {
  const def = CARD_BY_ID.get(card.printedId ?? card.i);
  const keys = (def?.effect?.abilities ?? [])
    .filter((ability) => ability.kind === 'activation_ability')
    .map((ability) => ability.key)
    .filter((key): key is string => typeof key === 'string' && key.length > 0);
  return keys.length > 0 ? keys : ['default'];
}

const DREAM_POTION_ID = 24;

/**
 * 梦境药剂只有在「牺牲自身（或神盾替身）后还存在可免费召唤的手牌」时才有效。
 * 召唤等级 = 场上牌数时，引擎先给出 dream_unavailable 的取消项、取消后状态
 * 原样回滚（见 `docs/reference/费用预检.txt`），无状态的策略会在该局面无限
 * 重复 activate → cancel。这里用视图可确定的条件提前排除这个必定无进展的动作。
 */
function dreamFreeSummonPossible(view: SeasonsGameView, seat: number): boolean {
  const player = view.players[seat];
  if (!player) return false;
  // 免费召唤要求 gauge > 离场后的场上牌数；离场会少一张，所以 gauge 必须 >= 当前场上数。
  if (player.gauge < player.played.length) return false;
  const hand = player.hand;
  if (!hand || hand.length === 0) return false;
  return hand.some((card) => {
    if (NON_HAND_SUMMON_CARDS.has(card.i)) return false;
    const def = CARD_BY_ID.get(card.i);
    if (!def) return false;
    if ((def.effect?.abilities ?? []).some((ability) => ability.kind === 'no_free_summon')) return false;
    return canSummonConditional(view, seat, card);
  });
}

function activateCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  const player = view.players[seat];
  if (!player) return [];
  const out: SeasonsAction[] = [];
  for (const card of player.played) {
    const errors = card.activationErrors;
    // 字段只在本回合本人可激活时出现；空对象表示所有能力都通过预检。
    if (errors === undefined) continue;
    if (card.i === DREAM_POTION_ID && !dreamFreeSummonPossible(view, seat)) continue;
    for (const key of activationKeys(card)) {
      if (key in errors) continue;
      out.push(
        key === 'default'
          ? { type: 'activate', cardUid: card.u }
          : { type: 'activate', cardUid: card.u, abilityKey: key },
      );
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
    const cost: Partial<Record<Element, number>> = { [element]: 1 };
    const plan = paymentSources(view, seat, cost);
    if (plan) out.push({ type: 'transmute', element, paidSources: plan });
  }
  return out;
}

const BADGE_LIMIT = 3;

function badgeCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  const player = view.players[seat];
  if (!player || player.badgesUsed >= BADGE_LIMIT) return [];
  const reserve = effectiveReserve(view, seat);
  const out: SeasonsAction[] = [];
  const fromPairs: [Element, Element][] = [];
  for (let i = 0; i < ELEMENTS.length; i += 1) {
    for (let j = i; j < ELEMENTS.length; j += 1) {
      const a = ELEMENTS[i] as Element;
      const b = ELEMENTS[j] as Element;
      const needA = a === b ? 2 : 1;
      const needB = a === b ? 2 : 1;
      if ((reserve[a] ?? 0) >= needA && (reserve[b] ?? 0) >= needB) fromPairs.push([a, b]);
    }
  }
  const toPairs: [Element, Element][] = [
    ['water', 'air'],
    ['fire', 'earth'],
    ['water', 'fire'],
    ['air', 'earth'],
  ];
  for (const from of fromPairs.slice(0, 6)) {
    for (const to of toPairs) {
      out.push({ type: 'use-badge', badgeType: 1, fromElements: from, toElements: to });
    }
    const cost: Partial<Record<Element, number>> = {};
    for (const element of from) cost[element] = (cost[element] ?? 0) + 1;
    const plan = paymentSources(view, seat, cost);
    if (plan) {
      out.push({ type: 'use-badge', badgeType: 1, fromElements: from, toElements: toPairs[0]!, paidSources: plan });
    }
  }
  out.push({ type: 'use-badge', badgeType: 2 });
  out.push({ type: 'use-badge', badgeType: 3 });
  return out;
}

function diceCandidates(view: SeasonsGameView): SeasonsAction[] {
  const actions: SeasonsAction[] = [];
  view.dice.forEach((die, index) => {
    if (die.pickedBy === null) actions.push({ type: 'draft-dice', dieIndex: index });
  });
  return actions;
}

export function generateCandidates(view: SeasonsGameView, seat: number): SeasonsAction[] {
  if (view.phase === 'ended') return [];
  let actions: SeasonsAction[];
  if (view.pendingChoice) {
    actions = choiceCandidates(view, seat, view.pendingChoice);
  } else if (view.phase === 'draft') {
    actions = draftCandidates(view, seat);
  } else if (view.phase === 'organize') {
    actions = organizeCandidates(view, seat);
  } else if (view.turnOwner === null) {
    actions = diceCandidates(view);
  } else if (view.turnOwner === seat) {
    actions = [
      ...summonCandidates(view, seat),
      ...activateCandidates(view, seat),
      ...transmuteCandidates(view, seat),
      ...badgeCandidates(view, seat),
      { type: 'end-turn' },
    ];
  } else {
    actions = [];
  }
  return dedupeAndSort(actions);
}
