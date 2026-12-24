/**
 * 生成供 tools/nn/model.py / scripts/nn_model_ref.py 对拍的 fixture：
 * 与 test/nn-model.test.ts 相同的 6 个真实 A2 样本（3 draft / 3 play）+
 * 确定性随机权重 `createRandomNnModelWeights('nn-model-parity')`。
 *
 * 用法：pnpm nn:parity-fixture -- --out data/nn/model-parity-fixture.json
 * 然后（在装了 torch 的机器上）：
 *   python3 scripts/nn_model_ref.py --input data/nn/model-parity-fixture.json --output /tmp/ref.json
 *   python3 tools/nn/model.py --input data/nn/model-parity-fixture.json --output /tmp/torch.json
 *   比较两个 JSON 的 results（float64 误差应 <= 1e-5）。
 */
import { writeFileSync } from 'node:fs';

import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';

import { createRng } from '../src/rng.js';
import { actorOf } from '../src/engine/actor.js';
import { generateCandidatesV2 } from '../src/policy/candidates-v2.js';
import { computePhiRule } from '../src/nn/phi-rule.js';
import { DraftKnowledgeBook, type FairDraftInfo } from '../src/policy/draft-info.js';
import { nnCardTable } from '../src/nn/card-table.js';
import { encodeSample } from '../src/nn/encoder.js';
import { createRandomNnModelWeights, nnModelContextFromState } from '../src/nn/model.js';

interface FixtureSample {
  id: string;
  view: SeasonsGameView;
  seat: number;
  draftInfo: FairDraftInfo;
  actions: { action: SeasonsAction; phi: number[] }[];
}

function collectFixtureSamples(seed: string, want: number): FixtureSample[] {
  const samples: FixtureSample[] = [];
  const rng = createRng(seed);
  const phases = new Set<string>();
  for (let game = 0; game < 40 && samples.length < want; game += 1) {
    const playerCount = game % 3 === 0 ? 4 : 2;
    let state: SeasonsState = seasons.setup(
      playerCount,
      { pool: 'standard' },
      createRng(`${seed}:g${game}:setup`),
    );
    const knowledge = new DraftKnowledgeBook();
    let seq = 0;
    while (samples.length < want && state.phase !== 'ended' && !seasons.finished(state)) {
      const actor = actorOf(state);
      if (actor === null) break;
      const views = Array.from({ length: playerCount }, (_, seat) =>
        seasons.view(state, seat, true),
      );
      const infos = views.map((seatView, seat) => knowledge.observe(seat, seatView));
      const view = views[actor]!;
      const draftInfo = infos[actor]!;
      const candidates = generateCandidatesV2(view, actor);
      if (candidates.length === 0) break;
      if (seq % 3 === 0) {
        const roundTrippedView = JSON.parse(JSON.stringify(view)) as SeasonsGameView;
        const actions = candidates.slice(0, 6).map((candidate) => ({
          action: candidate.action,
          phi: computePhiRule(view, actor, candidate.action).phi,
        }));
        phases.add(view.phase);
        samples.push({
          id: `${game}:${seq}`,
          view: roundTrippedView,
          seat: actor,
          draftInfo,
          actions,
        });
      }
      let advanced = false;
      for (let attempt = 0; attempt < 8; attempt += 1) {
        const action = candidates[rng.int(candidates.length)]!.action;
        const reduced = seasons.reduce(state, actor, action, {
          now: 0,
          rng: createRng(`${seed}:g${game}:w${seq}:${attempt}`),
        });
        if (!reduced.ok) continue;
        state = reduced.state;
        advanced = true;
        break;
      }
      if (!advanced) break;
      seq += 1;
    }
  }
  if (!phases.has('draft') || !phases.has('play')) throw new Error('fixture 未覆盖 draft/play');
  return samples;
}

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`);
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1]! : fallback;
}

const outPath = arg('out', 'data/nn/model-parity-fixture.json');

const allSamples = collectFixtureSamples('nn-model-parity', 40);
const draftSamples = allSamples.filter((entry) => entry.view.phase === 'draft').slice(0, 3);
const playSamples = allSamples.filter((entry) => entry.view.phase === 'play').slice(0, 3);
const samples = [...draftSamples, ...playSamples];
const table = nnCardTable();
const weights = createRandomNnModelWeights('nn-model-parity');
const cases = samples.map((sample) => {
  const encoded = encodeSample({
    view: sample.view,
    seat: sample.seat,
    candidates: sample.actions.map((entry) => ({ action: entry.action, phi: entry.phi })),
    draftInfo: sample.draftInfo,
  });
  const context = nnModelContextFromState(encoded.state);
  return {
    id: sample.id,
    state: encoded.state,
    actions: encoded.actions,
    context,
  };
});

writeFileSync(
  outPath,
  JSON.stringify({
    cardTable: table,
    weights: { parameters: weights },
    cases,
  }),
);
console.log(`wrote ${cases.length} cases to ${outPath}`);
