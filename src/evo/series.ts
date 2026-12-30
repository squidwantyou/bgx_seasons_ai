/**
 * 系列（series）验收：新 genome 必须稳定赢过全部历史已接受版本。
 *
 * 规则（2026-12-30, m01357）：对系列里每个对手分别统计胜率；每个对手都要
 * `winRate >= minWinRate` 且 95% Wilson 下界 > 0.5。胜/和局都只按 wins 计，
 * 和局算未胜，口径保守。
 */
import type { GenomeScore } from './evaluate.js';

export interface SeriesCheck {
  readonly opponentId: string;
  readonly games: number;
  readonly wins: number;
  readonly losses: number;
  readonly draws: number;
  readonly winRate: number;
  readonly wilsonLowerBound: number;
  readonly minWinRate: number;
  readonly passed: boolean;
}

/** 单侧 95% Wilson 置信下界；p 用 wins/games（和局不算胜）。 */
export function wilsonLowerBound(wins: number, games: number, z = 1.959963984540054): number {
  if (games <= 0) return 0;
  const p = wins / games;
  const z2 = z * z;
  const denominator = 1 + z2 / games;
  const center = (p + z2 / (2 * games)) / denominator;
  const margin = (z * Math.sqrt((p * (1 - p) + z2 / (4 * games)) / games)) / denominator;
  return Math.max(0, center - margin);
}

export function seriesChecksOf(
  validation: GenomeScore,
  opponentIds: readonly string[],
  minWinRate: number,
): SeriesCheck[] {
  return opponentIds.map((opponentId) => {
    const score = validation.byOpponent[opponentId];
    if (!score) throw new Error(`系列验证缺少对手：${opponentId}`);
    const wilson = wilsonLowerBound(score.wins, score.games);
    return {
      opponentId,
      games: score.games,
      wins: score.wins,
      losses: score.losses,
      draws: score.draws,
      winRate: score.winRate,
      wilsonLowerBound: wilson,
      minWinRate,
      passed: score.games > 0 && score.winRate >= minWinRate && wilson > 0.5,
    };
  });
}
