/**
 * NN 信息泄漏哨兵（`docs/NN_TRAINING.md` §2.2 验收项）：
 * - 视角外隐藏字段改动不影响 `encodeState`；
 * - NN 决策不依赖 `ctx.rng`；
 * - 编码只吃 `fairDraftInfo` 的公开字段（额外字段不生效，首抽身份不可见）。
 */
import { describe, expect, it } from 'vitest';
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';

import { actorOf } from '../src/engine/actor.js';
import { createRng } from '../src/rng.js';
import { generateActionsV2 } from '../src/policy/candidates-v2.js';
import { DraftKnowledgeBook, type FairDraftInfo } from '../src/policy/draft-info.js';
import { defaultParams } from '../src/policy/params.js';
import { buildNnModelFile, createRandomNnModelWeights } from '../src/nn/model.js';
import { encodeState } from '../src/nn/encoder.js';
import { createNnPolicyFromFile } from '../src/nn/policy.js';

interface Sample {
  view: SeasonsGameView;
  seat: number;
  draftInfo: FairDraftInfo;
  candidates: SeasonsAction[];
}

function collectSamples(seed: string, want = 12): Sample[] {
  const samples: Sample[] = [];
  const rng = createRng(seed);
  let state: SeasonsState = seasons.setup(2, { pool: 'standard' }, createRng(`${seed}:setup`));
  const book = new DraftKnowledgeBook();
  let seq = 0;
  while (samples.length < want && state.phase !== 'ended' && !seasons.finished(state)) {
    const actor = actorOf(state);
    if (actor === null) break;
    const views = Array.from({ length: 2 }, (_, seat) => seasons.view(state, seat, true));
    const infos = views.map((seatView, seat) => book.observe(seat, seatView));
    const view = views[actor]!;
    const candidates = generateActionsV2(view, actor);
    if (candidates.length === 0) break;
    samples.push({
      view: JSON.parse(JSON.stringify(view)) as SeasonsGameView,
      seat: actor,
      draftInfo: infos[actor]!,
      candidates,
    });
    let advanced = false;
    for (let attempt = 0; attempt < 8; attempt += 1) {
      const action = candidates[rng.int(candidates.length)]!;
      const reduced = seasons.reduce(state, actor, action, {
        now: 0,
        rng: createRng(`${seed}:w${seq}:${attempt}`),
      });
      if (!reduced.ok) continue;
      state = reduced.state;
      advanced = true;
      break;
    }
    if (!advanced) break;
    seq += 1;
  }
  return samples;
}

function sampleForPhase(samples: readonly Sample[], phase: 'draft' | 'play'): Sample {
  const hit = samples.find((sample) => sample.view.phase === phase);
  if (!hit) throw new Error(`样本里没有 ${phase} 阶段`);
  return hit;
}

describe('NN 信息泄漏哨兵', () => {
  it('隐藏字段哨兵：对手手牌/牌库/已抽/牌堆被替换后编码不变', () => {
    const samples = collectSamples('nn-leakage-sentinel');
    for (const sample of samples) {
      const mutated = structuredClone(sample.view);
      const sentinel = (mutated.players.find((player) => player.isYou)?.draftHand ?? []) as never;
      for (const player of mutated.players) {
        if (player.isYou) continue;
        player.hand = sentinel;
        player.library2 = sentinel;
        player.library3 = sentinel;
        player.drafted = sentinel;
      }
      expect(encodeState(mutated, sample.seat, sample.draftInfo)).toEqual(
        encodeState(sample.view, sample.seat, sample.draftInfo),
      );
    }
  });

  it('NN 决策不受 ctx.rng 影响', () => {
    const policy = createNnPolicyFromFile(
      buildNnModelFile(createRandomNnModelWeights('nn-leakage-policy')),
    );
    const samples = collectSamples('nn-leakage-rng');
    for (const sample of samples) {
      const base = {
        seat: sample.seat,
        params: defaultParams(),
        policyId: policy.id,
        draftInfo: sample.draftInfo,
      };
      const a = policy.decide(sample.view, sample.candidates, {
        ...base,
        rng: createRng('rng-a'),
      });
      const b = policy.decide(sample.view, sample.candidates, {
        ...base,
        rng: createRng('rng-b'),
      });
      expect(a.candidateIndex).toBe(b.candidateIndex);
      expect(a.score).toBe(b.score);
    }
  });

  it('编码只吃 fairDraftInfo 的公开字段', () => {
    const sample = sampleForPhase(collectSamples('nn-leakage-draftinfo', 22), 'draft');
    const baseline = encodeState(sample.view, sample.seat, sample.draftInfo);
    // 额外字段（模拟上游不小心塞进来的隐藏信息对象）不得进入编码。
    const augmented = {
      ...sample.draftInfo,
      hiddenFirstPicks: [{ seat: 1 - sample.seat, uids: [12345] }],
      fullState: { seed: 'leak', deckOrder: [1, 2, 3] },
    } as unknown as FairDraftInfo;
    expect(encodeState(sample.view, sample.seat, augmented)).toEqual(baseline);
    // 首抽身份不可见：fairDraftInfo 里只有 unknownFirstPicks 计数。
    expect(Object.keys(sample.draftInfo).sort()).toEqual([
      'knownDraftRemovals',
      'knownOpponentPicks',
      'playerCount',
      'seat',
      'unknownFirstPicks',
    ]);
  });
});
