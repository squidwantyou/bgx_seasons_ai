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
import { PlannerPolicyV4 } from '../policy/planner-v4.js';
import { makeGenomeV3 } from '../policy/schema3.js';
import { makeGenomeV4 } from '../policy/schema4.js';
import { reconstructStateFromView } from '../policy/view-state.js';
import { createRng } from '../rng.js';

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

export function createSeasonsBrain(input: unknown): SeasonsBrain {
  const raw =
    input && typeof input === 'object' && 'params' in input
      ? (input as { params?: unknown }).params
      : input;
  const isV4 = !!raw && typeof raw === 'object' && (raw as { schema?: unknown }).schema === 4;

  if (isV4) {
    const genome = makeGenomeV4(input);
    const policy = new PlannerPolicyV4(genome.params);
    return {
      genomeId: genome.id,
      draftPriorId: 'bga-winner-prior-v1',
      actorOf: actorOfView,
      decide(view, seat) {
        if (actorOfView(view) !== seat) return null;
        const candidates = generateCandidates(view, seat);
        if (candidates.length === 0) return null;
        const seed = [
          seat,
          view.phase,
          view.month,
          view.draftRound,
          view.currentPicker ?? '-',
          view.turnOwner ?? '-',
          view.pendingChoice?.key ?? '-',
          candidates.length,
        ].join(':');
        const context = {
          seat,
          rng: createRng(seed),
          params: defaultParams(),
          policyId: policy.id,
          rngSeed: seed,
        };
        const state = reconstructStateFromView(view, seat, seed);
        const decision = state
          ? policy.decideWithState(state, view, candidates, context)
          : policy.decide(view, candidates, context);
        return decision.action;
      },
    };
  }

  const genome = makeGenomeV3(input);
  const policy = new HeuristicPolicyV3(genome.params);

  return {
    genomeId: genome.id,
    draftPriorId: 'bga-winner-prior-v1',
    actorOf: actorOfView,
    decide(view, seat) {
      if (actorOfView(view) !== seat) return null;
      const candidates = generateCandidates(view, seat);
      if (candidates.length === 0) return null;
      // 同一视图的 tie-break 可复现；视图变化时自然换 seed。
      const seed = [
        seat,
        view.phase,
        view.month,
        view.draftRound,
        view.currentPicker ?? '-',
        view.turnOwner ?? '-',
        view.pendingChoice?.key ?? '-',
        candidates.length,
      ].join(':');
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
