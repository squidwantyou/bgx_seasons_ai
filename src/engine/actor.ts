/**
 * 四季的 actor 判定。不能只用 seasons.turn()：
 * draft / organize / 选骰阶段的行动者语义各不相同。
 */
import type { SeasonsState } from '@bgx/seasons/server/engine';

export function actorOf(state: SeasonsState): number | null {
  if (state.phase === 'ended') return null;
  if (state.pendingChoice) return state.pendingChoice.choosingSeat;
  if (state.phase === 'draft') {
    const player = state.players.find((item) => item.drafted.length === state.draftRound);
    return player ? player.seat : null;
  }
  if (state.phase === 'organize') {
    const player = state.players.find((item) => !item.organizeDone);
    return player ? player.seat : null;
  }
  if (state.turnOwner === null) return state.currentPicker;
  return state.turnOwner;
}
