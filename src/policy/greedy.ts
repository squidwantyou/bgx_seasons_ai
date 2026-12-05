/**
 * 贪心 baseline：只看“这一步立刻拿到多少好处”，用来检验启发式不是
 * 只靠“比随机好”。它不看牌面效果，只看牌面分与固定动作收益。
 */
import { CARD_BY_ID } from '@bgx/seasons/server/cards/base';
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import type { DecisionContext, PolicyDecision, SeasonsPolicy } from './types.js';

function cardPoints(view: SeasonsGameView, seat: number, uid: number): number {
  const player = view.players[seat];
  const card =
    player?.hand?.find((item) => item.u === uid) ??
    player?.played.find((item) => item.u === uid) ??
    player?.drafted?.find((item) => item.u === uid);
  return card ? (CARD_BY_ID.get(card.i)?.points ?? 0) : 0;
}

function greedyScore(action: SeasonsAction, view: SeasonsGameView, seat: number): number {
  switch (action.type) {
    case 'summon':
      return cardPoints(view, seat, action.cardUid);
    case 'activate':
      return 0.5;
    case 'transmute':
      return 0.8;
    case 'use-badge':
      return action.badgeType === 3 ? 1 : 0.1;
    case 'draft-pick':
      return cardPoints(view, seat, action.cardUid);
    case 'organize':
      return action.cardUids.reduce((total, uid) => total + cardPoints(view, seat, uid), 0);
    case 'end-turn':
      return 0;
    case 'resolve-choice':
      return 0.2;
    default:
      return 0;
  }
}

export class GreedyPolicy implements SeasonsPolicy {
  readonly id = 'greedy-v1';

  decide(
    view: SeasonsGameView,
    candidates: readonly SeasonsAction[],
    ctx: DecisionContext,
  ): PolicyDecision {
    if (candidates.length === 0) throw new Error('GreedyPolicy 收到空候选');
    let best = Number.NEGATIVE_INFINITY;
    let chosen = 0;
    for (let index = 0; index < candidates.length; index += 1) {
      const action = candidates[index];
      if (!action) continue;
      const score = greedyScore(action, view, ctx.seat);
      if (score > best) {
        best = score;
        chosen = index;
      }
    }
    const action = candidates[chosen];
    if (!action) throw new Error('GreedyPolicy 候选下标越界');
    return { action, candidateIndex: chosen, score: best, reason: 'greedy' };
  }
}
