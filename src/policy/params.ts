/**
 * 策略参数（SPEC §7.6 的 v1 初始值）。
 *
 * P1 只用随机合法策略，但参数类型先定下来，后续启发式/进化不再改接口。
 */
export interface PolicyWeights {
  readonly cardPoints: number;
  readonly crystal: number;
  readonly energy: number;
  readonly gauge: number;
  readonly hand: number;
  readonly tempo: number;
  readonly badge: number;
  readonly risk: number;
}

export interface PolicyThresholds {
  readonly minSummonScore: number;
  readonly endTurnBias: number;
}

export interface SeasonsParams {
  readonly schema: 1;
  readonly game: 'seasons';
  readonly players: 2;
  readonly policy: string;
  readonly weights: PolicyWeights;
  readonly thresholds: PolicyThresholds;
}

export const DEFAULT_WEIGHTS: PolicyWeights = Object.freeze({
  cardPoints: 1.0,
  crystal: 0.8,
  energy: 0.6,
  gauge: 0.5,
  hand: 0.4,
  tempo: 0.7,
  badge: 0.3,
  risk: -0.6,
});

export function defaultParams(): SeasonsParams {
  return {
    schema: 1,
    game: 'seasons',
    players: 2,
    policy: 'heuristic-v1',
    weights: DEFAULT_WEIGHTS,
    thresholds: { minSummonScore: 0, endTurnBias: 0 },
  };
}
