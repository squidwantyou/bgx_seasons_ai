/**
 * 给 chushou（或其它普通玩家客户端）用的纯决策入口。
 *
 * 输入只有服务端按 viewer 裁剪过的 `SeasonsGameView`，不接触权威 state；
 * genome 作为外部 JSON 传入，换 genome 不需要重新打包。
 */
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { defaultParams } from '../policy/params.js';
import { generateCandidates } from '../policy/candidates.js';
import { HeuristicPolicyV3 } from '../policy/heuristic-v3.js';
import { HeuristicPolicyV5 } from '../policy/heuristic-v5.js';
import { PlannerPolicyV4 } from '../policy/planner-v4.js';
import { makeGenomeV3 } from '../policy/schema3.js';
import { makeGenomeV4 } from '../policy/schema4.js';
import { makeGenomeV5 } from '../policy/schema5.js';
import { reconstructStateFromView } from '../policy/view-state.js';
import { createRng } from '../rng.js';
import type { SeasonsPolicy } from '../policy/types.js';

/**
 * Number of independent hidden-state determinizations voted per play decision
 * for schema 4. The view-only benchmark (docs/GENOME_V4_DESIGN.md §7) showed a
 * single determinization is no better than the prior, while averaging 4
 * determinizations is clearly stronger; keep this in sync with that report.
 */
const PLANNER_DETERMINIZATIONS = 4;

export interface SeasonsBrain {
  readonly genomeId: string;
  /** Identifies the draft model baked into this bundle (not the genome). */
  readonly draftPriorId: string;
  actorOf(view: SeasonsGameView): number | null;
  decide(view: SeasonsGameView, seat: number): SeasonsAction | null;
}

/** 与 src/engine/actor.ts 相同的语义，但只看视图。 */
export function actorOfView(view: SeasonsGameView): number | null {
  if (view.phase === 'ended' || view.result) return null;
  if (view.pendingChoice) return view.pendingChoice.choosingSeat;
  if (view.phase === 'draft') {
    const player = view.players.find((item) => {
      const drafted = Array.isArray(item.drafted) ? item.drafted.length : (item.draftedCount ?? 0);
      return drafted === view.draftRound;
    });
    return player ? player.seat : null;
  }
  if (view.phase === 'organize') {
    const player = view.players.find((item) => !item.organizeDone);
    return player ? player.seat : null;
  }
  if (view.turnOwner === null) return view.currentPicker;
  return view.turnOwner;
}

function decisionSeed(
  view: SeasonsGameView,
  seat: number,
  candidates: readonly unknown[],
): string {
  // 同一视图的 tie-break 可复现；视图变化时自然换 seed。
  return [
    seat,
    view.phase,
    view.month,
    view.draftRound,
    view.currentPicker ?? '-',
    view.turnOwner ?? '-',
    view.pendingChoice?.key ?? '-',
    candidates.length,
  ].join(':');
}

function plainBrain(genomeId: string, policy: SeasonsPolicy): SeasonsBrain {
  return {
    genomeId,
    draftPriorId: 'bga-winner-prior-v1',
    actorOf: actorOfView,
    decide(view, seat) {
      if (actorOfView(view) !== seat) return null;
      const candidates = generateCandidates(view, seat);
      if (candidates.length === 0) return null;
      const seed = decisionSeed(view, seat, candidates);
      const decision = policy.decide(view, candidates, {
        seat,
        rng: createRng(seed),
        params: defaultParams(),
        policyId: policy.id,
      });
      return decision.action;
    },
  };
}

export function createSeasonsBrain(input: unknown): SeasonsBrain {
  const raw =
    input && typeof input === 'object' && 'params' in input
      ? (input as { params?: unknown }).params
      : input;
  const schema = !!raw && typeof raw === 'object' ? (raw as { schema?: unknown }).schema : undefined;

  if (schema === 4) {
    const genome = makeGenomeV4(input);
    const policy = new PlannerPolicyV4(genome.params);
    const planner = genome.params.planner;
    return {
      genomeId: genome.id,
      draftPriorId: 'bga-winner-prior-v1',
      actorOf: actorOfView,
      decide(view, seat) {
        if (actorOfView(view) !== seat) return null;
        const candidates = generateCandidates(view, seat);
        if (candidates.length === 0) return null;
        const seed = decisionSeed(view, seat, candidates);
        const context = {
          seat,
          rng: createRng(seed),
          params: defaultParams(),
          policyId: policy.id,
          rngSeed: seed,
        };
        const prior = policy.decide(view, candidates, context);
        const inPlay =
          view.phase === 'play' &&
          view.turnOwner !== null &&
          view.pendingChoice === null &&
          view.month >= planner.minMonth &&
          candidates.length > 1;
        if (!inPlay) return prior.action;

        const votes = new Map<number, number>();
        let reconstructed = 0;
        for (let index = 0; index < PLANNER_DETERMINIZATIONS; index += 1) {
          const state = reconstructStateFromView(view, seat, `${seed}:d${index}`);
          if (!state) continue;
          reconstructed += 1;
          const decision = policy.decideWithState(state, view, candidates, context);
          votes.set(decision.candidateIndex, (votes.get(decision.candidateIndex) ?? 0) + 1);
        }
        if (reconstructed === 0) return prior.action;
        let best = prior.candidateIndex;
        let bestVotes = votes.get(best) ?? 0;
        for (const [candidateIndex, count] of votes) {
          if (count > bestVotes) {
            best = candidateIndex;
            bestVotes = count;
          }
        }
        return candidates[best] ?? prior.action;
      },
    };
  }

  if (schema === 5) {
    const genome = makeGenomeV5(input);
    return plainBrain(genome.id, new HeuristicPolicyV5(genome.params));
  }

  const genome = makeGenomeV3(input);
  return plainBrain(genome.id, new HeuristicPolicyV3(genome.params));
}
