import { readFileSync } from 'node:fs';
import { runA2Game } from '../src/engine/a2.js';
import { AppError } from '../src/errors.js';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import { PlannerPolicyV4 } from '../src/policy/planner-v4.js';
import { reconstructStateFromView } from '../src/policy/view-state.js';
import { loadStartGenome } from '../src/evo/evolve-v3.js';
import { createRng } from '../src/rng.js';
import { defaultParams } from '../src/policy/params.js';
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import type { DecisionContext, PolicyDecision, SeasonsPolicy } from '../src/policy/types.js';

const games = Number(process.argv[2] ?? 16);
const seedBase = process.argv[3] ?? 'viewbrain:v3:2';
const K = Number(process.argv[4] ?? 1);
const candidateLimit = Number(process.argv[5] ?? 6);
const minMonth = Number(process.argv[6] ?? 12);
const oppPath = process.argv[7] ?? 'data/evolve-v3/champion.json';
const playouts = Number(process.argv[8] ?? 0);
const v4 = JSON.parse(readFileSync('data/evolve-v4/best.json', 'utf8'));
const params = {
  ...(v4.params ?? v4),
  planner: {
    ...(v4.params ?? v4).planner,
    candidateLimit,
    minMonth,
    ...(playouts > 0 ? { playouts } : {}),
  },
};
const planner = new PlannerPolicyV4(params);
const opponent = new HeuristicPolicyV3(loadStartGenome(oppPath).params);

class ViewTunePolicy implements SeasonsPolicy {
  readonly id = `view-tune-k${K}-c${candidateLimit}-m${minMonth}${playouts > 0 ? `-p${playouts}` : ''}`;
  decide(view: SeasonsGameView, candidates: readonly SeasonsAction[], ctx: DecisionContext): PolicyDecision {
    const seed = [ctx.seat, view.phase, view.month, view.draftRound, view.currentPicker ?? '-', view.turnOwner ?? '-', view.pendingChoice?.key ?? '-', candidates.length].join(':');
    const baseCtx = { seat: ctx.seat, rng: createRng(seed), params: defaultParams(), policyId: planner.id, rngSeed: seed };
    const prior = planner.decide(view, candidates, baseCtx);
    const inPlay = view.phase === 'play' && view.turnOwner !== null && view.pendingChoice === null;
    if (!inPlay || view.month < minMonth || candidates.length <= 1) return prior;
    const votes = new Map<number, number>();
    for (let i = 0; i < K; i += 1) {
      const state = reconstructStateFromView(view, ctx.seat, `${seed}:d${i}`);
      if (!state) continue;
      const decision = planner.decideWithState(state, view, candidates, baseCtx);
      votes.set(decision.candidateIndex, (votes.get(decision.candidateIndex) ?? 0) + 1);
    }
    let best = prior.candidateIndex;
    let bestVotes = votes.get(best) ?? 0;
    for (const [index, count] of votes) if (count > bestVotes) { best = index; bestVotes = count; }
    return { action: candidates[best]!, candidateIndex: best, score: bestVotes, reason: `tune k=${K}` };
  }
}
let wins = 0, losses = 0, draws = 0, failures = 0, margin = 0;
const started = performance.now();
for (let i = 0; i < games; i += 1) {
  let r;
  try {
    r = runA2Game({ seed: `${seedBase}:${i}`, policy: new ViewTunePolicy(), opponent, focusSeat: 0, computeHashes: false });
  } catch (error) {
    // A rare engine-level infinite loop (ERR_STEP_LIMIT) must not drop the rest
    // of the batch: count it as a loss with the same margin penalty as the
    // v5/v3 evaluators and keep going.
    if (error instanceof AppError && error.code === 'ERR_STEP_LIMIT') {
      failures += 1;
      losses += 1;
      margin -= 200;
      console.log(`game ${i}: failed (step limit)`);
      continue;
    }
    throw error;
  }
  const my = r.scores[0] ?? 0, other = r.scores[1] ?? 0;
  margin += my - other;
  if (r.draw) draws += 1; else if (r.winner === 0) wins += 1; else losses += 1;
  console.log(`game ${i}: winner=${r.winner} scores=${r.scores.join('-')} ms=${r.durationMs.toFixed(0)}`);
}
console.log(JSON.stringify({ games, wins, losses, draws, failures, winRate: (wins + draws * 0.5) / games, avgMargin: margin / games, elapsedSec: (performance.now() - started) / 1000 }));
