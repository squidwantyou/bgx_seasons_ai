import { mkdtemp, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';

import { describe, expect, it } from 'vitest';
import { seasons } from '@bgx/seasons/server/engine';

import { createRng } from '../src/rng.js';
import { actorOf } from '../src/engine/actor.js';
import { generateCandidatesV2 } from '../src/policy/candidates-v2.js';
import { fairDraftInfo } from '../src/policy/draft-info.js';
import type { SeasonsPolicy } from '../src/policy/types.js';
import type { BcSample, BcSplit } from '../src/training/bc-export.js';
import {
  BcEvalCollector,
  evaluateBcFile,
  evaluateBcSamples,
  readBcSamples,
  scoreBcSample,
} from '../src/training/bc-eval.js';

function draftSample(
  overrides: {
    readonly matchId?: string;
    readonly seq?: number;
    readonly split?: BcSplit;
    readonly playerCount?: number;
    readonly humanIndex?: number;
    readonly matchKind?: BcSample['matchKind'];
    readonly forced?: boolean;
  } = {},
): BcSample {
  let state = seasons.setup(2, { pool: 'standard' }, createRng(`bc-eval:${overrides.matchId ?? 'm1'}`));
  const seat = actorOf(state);
  if (seat === null) throw new Error('no draft actor');
  const view = seasons.view(state, seat, true);
  const candidates = generateCandidatesV2(view, seat).map((entry) => entry.action);
  const humanIndex = overrides.humanIndex ?? 0;
  const humanAction = candidates[humanIndex];
  if (humanAction === undefined) throw new Error(`no candidate at ${humanIndex}`);
  return {
    metadata: {
      sampleVersion: 2,
      generatorVersion: 'test',
      engineFingerprint: 'fp',
      matchId: overrides.matchId ?? 'm1',
      seat,
      seq: overrides.seq ?? 0,
      split: overrides.split ?? 'val',
      playerCount: overrides.playerCount ?? 2,
    },
    phase: view.phase,
    view,
    draftInfo: fairDraftInfo(seat, [view]),
    candidates,
    humanAction,
    humanIndex,
    matchKind: overrides.matchKind ?? 'exact',
    forced: overrides.forced ?? false,
  };
}

function pickIndexPolicy(index: number): SeasonsPolicy {
  return {
    id: `pick-index-${index}`,
    decide(_view, candidates) {
      const action = candidates[index];
      if (action === undefined) throw new Error(`missing candidate ${index}`);
      return { action, candidateIndex: index, score: 0 };
    },
  };
}

describe('BC 离线评估', () => {
  it('scoreBcSample 以 humanIndex 为标签判断 top-1', () => {
    const sample = draftSample({ humanIndex: 1 });
    expect(scoreBcSample(sample, pickIndexPolicy(1)).matched).toBe(true);
    expect(scoreBcSample(sample, pickIndexPolicy(0))).toMatchObject({
      chosenIndex: 0,
      matched: false,
    });
  });

  it('按 phase / playerCount / matchKind / split 汇总', () => {
    const exact = draftSample({ matchId: 'm1', humanIndex: 0, matchKind: 'exact', split: 'val' });
    const payment = draftSample({
      matchId: 'm2',
      humanIndex: 0,
      matchKind: 'payment_only',
      split: 'train',
      playerCount: 3,
    });
    const forced = draftSample({
      matchId: 'm3',
      humanIndex: 1,
      matchKind: 'forced',
      split: 'val',
      forced: true,
    });

    // Use a collector directly so the three samples can share one policy that always picks 0.
    const collector = new BcEvalCollector();
    collector.add(exact, true, false);
    collector.add(payment, false, false);
    collector.add(forced, true, false);
    const summary = collector.summary();
    expect(summary).toMatchObject({ samples: 3, matched: 2, top1: 2 / 3 });
    expect(summary.byMatchKind).toEqual({
      exact: { samples: 1, matched: 1, errors: 0, top1: 1 },
      forced: { samples: 1, matched: 1, errors: 0, top1: 1 },
      payment_only: { samples: 1, matched: 0, errors: 0, top1: 0 },
    });
    expect(summary.bySplit).toEqual({
      train: { samples: 1, matched: 0, errors: 0, top1: 0 },
      val: { samples: 2, matched: 2, errors: 0, top1: 1 },
    });
    expect(summary.byPlayerCount).toEqual({
      '2': { samples: 2, matched: 2, errors: 0, top1: 1 },
      '3': { samples: 1, matched: 0, errors: 0, top1: 0 },
    });
    expect(summary.byPhase.draft).toEqual({ samples: 3, matched: 2, errors: 0, top1: 2 / 3 });
  });

  it('策略抛错或返回越界下标记为 error 与 miss，不中断其余样本', () => {
    const sample = draftSample();
    const throwing: SeasonsPolicy = {
      id: 'throws',
      decide() {
        throw new Error('policy failed');
      },
    };
    const summary = evaluateBcSamples([sample, draftSample({ matchId: 'm2' })], throwing);
    expect(summary).toMatchObject({ samples: 2, matched: 0, errors: 2, top1: 0 });

    const outOfRange: SeasonsPolicy = {
      id: 'out-of-range',
      decide(_view, candidates) {
        return { action: candidates[0]!, candidateIndex: 999, score: 0 };
      },
    };
    expect(evaluateBcSamples([sample], outOfRange)).toMatchObject({
      samples: 1,
      matched: 0,
      errors: 1,
    });
  });

  it('gz JSONL 流式读取、split 过滤与 limit', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'bc-eval-'));
    const file = join(dir, 'samples.jsonl.gz');
    const samples = [
      draftSample({ matchId: 'm1', seq: 0, split: 'val', humanIndex: 0 }),
      draftSample({ matchId: 'm2', seq: 0, split: 'train', humanIndex: 0 }),
      draftSample({ matchId: 'm3', seq: 0, split: 'val', humanIndex: 1 }),
    ];
    const text = samples.map((sample) => JSON.stringify(sample)).join('\n');
    await writeFile(file, gzipSync(Buffer.from(`${text}\n`, 'utf8')));

    const read: string[] = [];
    for await (const sample of readBcSamples(file)) read.push(sample.metadata.matchId);
    expect(read).toEqual(['m1', 'm2', 'm3']);

    const validated = await evaluateBcFile(file, pickIndexPolicy(0), { split: 'val' });
    expect(validated).toMatchObject({ samples: 2, matched: 1, errors: 0, top1: 0.5 });
    expect(Object.keys(validated.bySplit)).toEqual(['val']);

    const limited = await evaluateBcFile(file, pickIndexPolicy(0), { split: 'val', limit: 1 });
    expect(limited).toMatchObject({ samples: 1, matched: 1, errors: 0, top1: 1 });
  });
});
