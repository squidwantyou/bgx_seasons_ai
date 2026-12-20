/**
 * M1 神经网络推理基准（T9.21）。
 *
 * 用法：`pnpm nn:bench`（可选 `-- --reps 200`）。
 * 对一组确定性自对弈局面（draft / play / organize 各取一例）测量：
 *   - 前向 forward 单次耗时（avg / p50 / p90，200 次）
 *   - 完整决策单次耗时（生成候选 → 5 候选 φ_rule → 编码 → 前向）
 * 只做计时，不落盘、不联网。数值与 parity 无关（权重为随机初始化）。
 */
import { performance } from 'node:perf_hooks';
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';
import { createRng } from '../src/rng.js';
import { actorOf } from '../src/engine/actor.js';
import { generateCandidatesV2 } from '../src/policy/candidates-v2.js';
import { computePhiRule } from '../src/nn/phi-rule.js';
import { DraftKnowledgeBook, type FairDraftInfo } from '../src/policy/draft-info.js';
import { encodeSample } from '../src/nn/encoder.js';
import { createNnModel, createRandomNnModelWeights, nnModelContextFromState } from '../src/nn/model.js';

interface Fixture {
  phase: string;
  seed: string;
  view: ReturnType<typeof seasons.view>;
  seat: number;
  candidateCount: number;
  encoded: ReturnType<typeof encodeSample>;
  draftInfo: FairDraftInfo;
}

function capture(seed: string): Fixture[] {
  let state: SeasonsState = seasons.setup(2, { pool: 'standard' }, createRng(`${seed}:setup`));
  const knowledge = new DraftKnowledgeBook();
  const rng = createRng(seed);
  const wanted = new Set(['draft', 'play', 'organize']);
  const captured: Fixture[] = [];
  let seq = 0;
  while (state.phase !== 'ended' && !seasons.finished(state) && wanted.size > 0) {
    const actor = actorOf(state);
    if (actor === null) break;
    const views = [0, 1].map((seat) => seasons.view(state, seat, true));
    const infos = views.map((v, seat) => knowledge.observe(seat, v));
    const view = views[actor]!;
    const candidates = generateCandidatesV2(view, actor);
    if (candidates.length === 0) break;
    const phase = state.phase;
    if (wanted.has(phase) && candidates.length >= 5) {
      const actions = candidates.slice(0, 5).map((c) => ({ action: c.action, phi: computePhiRule(view, actor, c.action).phi }));
      const encoded = encodeSample({ view, seat: actor, candidates: actions, draftInfo: infos[actor]! });
      captured.push({ phase, seed, view, seat: actor, candidateCount: candidates.length, encoded, draftInfo: infos[actor]! });
      wanted.delete(phase);
    }
    let ok = false;
    for (let attempt = 0; attempt < 8; attempt++) {
      const action = candidates[rng.int(candidates.length)]!.action;
      const reduced = seasons.reduce(state, actor, action, { now: 0, rng: createRng(`${seed}:w${seq}:${attempt}`) });
      if (reduced.ok) {
        state = reduced.state;
        ok = true;
        break;
      }
    }
    if (!ok) break;
    seq += 1;
  }
  return captured;
}

function stats(values: number[]): { avg: number; p50: number; p90: number } {
  const sorted = [...values].sort((a, b) => a - b);
  return {
    avg: values.reduce((a, b) => a + b, 0) / values.length,
    p50: sorted[Math.floor(sorted.length / 2)]!,
    p90: sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.9))]!,
  };
}

function measure(reps: number, fn: () => void): { avg: number; p50: number; p90: number } {
  for (let i = 0; i < 10; i += 1) fn();
  const times: number[] = [];
  for (let i = 0; i < reps; i += 1) {
    const t0 = performance.now();
    fn();
    times.push(performance.now() - t0);
  }
  return stats(times);
}

function fullDecision(fixture: Fixture, model: ReturnType<typeof createNnModel>): number {
  const candidates = generateCandidatesV2(fixture.view, fixture.seat);
  const actions = candidates.slice(0, 5).map((c) => ({ action: c.action, phi: computePhiRule(fixture.view, fixture.seat, c.action).phi }));
  const encoded = encodeSample({ view: fixture.view, seat: fixture.seat, candidates: actions, draftInfo: fixture.draftInfo });
  const input = { state: encoded.state, actions: encoded.actions, context: nnModelContextFromState(encoded.state) };
  model.forward(input);
  return candidates.length;
}

const repsArg = process.argv.indexOf('--reps');
const reps = repsArg >= 0 ? Math.max(20, Number(process.argv[repsArg + 1]) || 200) : 200;
const weights = createRandomNnModelWeights('nn-bench');
const model = createNnModel(weights);
const fixtures = ['nn-bench-draft', 'nn-bench-play', 'nn-bench-organize'].flatMap((seed) => capture(seed));
let failures = 0;
for (const fixture of fixtures) {
  const t = fixture.encoded.state;
  const tokens = {
    cards: t.cardTokens.length,
    players: t.playerTokens.length,
    dice: t.diceTokens.length,
    history: t.historyTokens.length,
  };
  const context = nnModelContextFromState(t);
  const input = { state: t, actions: fixture.encoded.actions, context };
  const forward = measure(reps, () => model.forward(input));
  const decisionReps = fixture.phase === 'organize' ? Math.min(reps, 10) : reps;
  const decision = measure(decisionReps, () => fullDecision(fixture, model));
  console.log(
    `${fixture.phase.padEnd(8)} tokens(cards=${tokens.cards},players=${tokens.players},dice=${tokens.dice},history=${tokens.history}) candidates=${fixture.candidateCount} ` +
      `forward avg=${forward.avg.toFixed(3)} p50=${forward.p50.toFixed(3)} p90=${forward.p90.toFixed(3)}ms ` +
      `decision avg=${decision.avg.toFixed(3)} p50=${decision.p50.toFixed(3)} p90=${decision.p90.toFixed(3)}ms`,
  );
  if (fixture.phase === 'organize' && decision.avg < 20) failures += 1;
}
if (failures > 0) process.exitCode = 1;
