import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';

import { describe, expect, it } from 'vitest';
import { seasons } from '@bgx/seasons/server/engine';

import { createRng } from '../src/rng.js';
import { actorOf } from '../src/engine/actor.js';
import { generateCandidatesV2 } from '../src/policy/candidates-v2.js';
import { fairDraftInfo } from '../src/policy/draft-info.js';
import type { BcSample, BcSplit } from '../src/training/bc-export.js';
import { BC_SHARD_VERSION, encodeBcShardRecord, shardFileName } from '../src/training/bc-shards.js';
import { NN_ENCODER_VERSION } from '../src/nn/encoder.js';
import { nnCardTable } from '../src/nn/card-table.js';
import { createNnPolicyFromFile } from '../src/nn/policy.js';
import { buildNnModelFile, createRandomNnModelWeights } from '../src/nn/model.js';

function draftSample(
  overrides: {
    readonly matchId?: string;
    readonly seq?: number;
    readonly split?: BcSplit;
    readonly humanIndex?: number;
  } = {},
): BcSample {
  const matchId = overrides.matchId ?? 'm1';
  const state = seasons.setup(2, { pool: 'standard' }, createRng(`nn-shards:${matchId}`));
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
      matchId,
      seat,
      seq: overrides.seq ?? 0,
      split: overrides.split ?? 'val',
      playerCount: 2,
    },
    phase: view.phase,
    view,
    draftInfo: fairDraftInfo(seat, [view]),
    candidates,
    humanAction,
    humanIndex,
    matchKind: 'exact',
    forced: false,
  };
}

describe('M2 BC shard', () => {
  it('records encoder output + labels with the current contract versions', () => {
    const sample = draftSample({ matchId: 'm-contract', humanIndex: 1 });
    const record = encodeBcShardRecord(sample);
    expect(record.version).toBe(BC_SHARD_VERSION);
    expect(record.encoderVersion).toBe(NN_ENCODER_VERSION);
    expect(record.cardPoolHash).toBe(nnCardTable().cardPoolHash);
    expect(record.phase).toBe(sample.phase);
    expect(record.matchId).toBe('m-contract');
    expect(record.seat).toBe(sample.metadata.seat);
    expect(record.seq).toBe(0);
    expect(record.split).toBe('val');
    expect(record.playerCount).toBe(2);
    expect(record.matchKind).toBe('exact');
    expect(record.humanIndex).toBe(1);
    expect(record.actions).toHaveLength(sample.candidates.length);
    expect(record.state).toBeDefined();
    expect(record.actions[0]!.phi).toHaveLength(16);
    expect(record.state.globalFeatures).toHaveLength(64);
    expect(record.state.choiceContext).toHaveLength(16);
  });

  it('rejects an out-of-range humanIndex', () => {
    const sample = draftSample({ matchId: 'm-bad' });
    expect(() => encodeBcShardRecord({ ...sample, humanIndex: sample.candidates.length })).toThrow(
      /invalid humanIndex/,
    );
  });

  it('carries labelReward only when provided (AWR self-play)', () => {
    const sample = draftSample({ matchId: 'm-awr' });
    expect(encodeBcShardRecord(sample).labelReward).toBeUndefined();
    expect(encodeBcShardRecord(sample, { labelReward: 12.5 }).labelReward).toBe(12.5);
  });

  it('shardFileName is deterministic and zero-padded', () => {
    expect(shardFileName('train', 0)).toBe('train-00000.jsonl.gz');
    expect(shardFileName('val', 12)).toBe('val-00012.jsonl.gz');
  });

  it('CLI never splits a match and writes split-specific shards + manifest', () => {
    const dir = mkdtempSync(join(tmpdir(), 'nn-shards-'));
    try {
      const input = join(dir, 'samples.jsonl');
      const samples = [
        draftSample({ matchId: 'm-train', seq: 0, split: 'train' }),
        draftSample({ matchId: 'm-train', seq: 1, split: 'train', humanIndex: 1 }),
        draftSample({ matchId: 'm-train', seq: 2, split: 'train' }),
        draftSample({ matchId: 'm-val', seq: 0, split: 'val', humanIndex: 1 }),
        draftSample({ matchId: 'm-val', seq: 1, split: 'val' }),
      ];
      writeFileSync(input, samples.map((sample) => `${JSON.stringify(sample)}\n`).join(''));
      const out = join(dir, 'shards');
      execFileSync(
        'npx',
        [
          'tsx',
          '--tsconfig',
          'tsconfig.runtime.json',
          'scripts/export-nn-shards.ts',
          '--input',
          input,
          '--out',
          out,
          '--shard-size',
          '2',
        ],
        { cwd: join(import.meta.dirname, '..'), stdio: 'pipe' },
      );
      const manifest = JSON.parse(readFileSync(join(out, 'manifest.json'), 'utf8')) as {
        totals: { samples: number; matches: number };
        splits: Record<string, { samples: number; matches: number; shards: { file: string; samples: number; matches: number }[] }>;
      };
      expect(manifest.totals).toEqual({ samples: 5, matches: 2 });
      expect(manifest.splits['train']!.samples).toBe(3);
      expect(manifest.splits['val']!.samples).toBe(2);
      // A 3-sample match with shard-size 2 stays in one shard.
      expect(manifest.splits['train']!.shards).toHaveLength(1);
      expect(manifest.splits['train']!.shards[0]!.samples).toBe(3);
      expect(manifest.splits['val']!.shards).toHaveLength(1);
      const trainRecords = gunzipSync(readFileSync(join(out, manifest.splits['train']!.shards[0]!.file)))
        .toString('utf8')
        .trim()
        .split('\n')
        .map((line) => JSON.parse(line) as { matchId: string; split: string });
      expect(trainRecords.map((record) => record.matchId)).toEqual(['m-train', 'm-train', 'm-train']);
      expect(trainRecords.every((record) => record.split === 'train')).toBe(true);
      const valRecords = gunzipSync(readFileSync(join(out, manifest.splits['val']!.shards[0]!.file)))
        .toString('utf8')
        .trim()
        .split('\n')
        .map((line) => JSON.parse(line) as { matchId: string });
      expect(valRecords.map((record) => record.matchId)).toEqual(['m-val', 'm-val']);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('NN policy', () => {
  it('decides over candidates with the M1 forward and keeps the index contract', () => {
    const weights = createRandomNnModelWeights('nn-policy-test');
    const policy = createNnPolicyFromFile(buildNnModelFile(weights));
    const sample = draftSample({ matchId: 'm-policy', humanIndex: 1 });
    const decision = policy.decide(sample.view, sample.candidates, {
      seat: sample.metadata.seat,
      rng: createRng('nn-policy'),
      params: {} as never,
      policyId: policy.id,
      draftInfo: sample.draftInfo,
    });
    expect(decision.candidateIndex).toBeGreaterThanOrEqual(0);
    expect(decision.candidateIndex).toBeLessThan(sample.candidates.length);
    expect(decision.action).toBe(sample.candidates[decision.candidateIndex]);
    expect(Number.isFinite(decision.score)).toBe(true);
    expect(policy.id).toBe(`nn:${nnCardTable().cardPoolHash.slice(0, 8)}`);
    // Deterministic on repeat calls.
    const again = policy.decide(sample.view, sample.candidates, {
      seat: sample.metadata.seat,
      rng: createRng('nn-policy-2'),
      params: {} as never,
      policyId: policy.id,
      draftInfo: sample.draftInfo,
    });
    expect(again.candidateIndex).toBe(decision.candidateIndex);
  });

  it('throws on empty candidates', () => {
    const policy = createNnPolicyFromFile(
      buildNnModelFile(createRandomNnModelWeights('nn-policy-empty')),
    );
    const sample = draftSample({ matchId: 'm-empty' });
    expect(() =>
      policy.decide(sample.view, [], {
        seat: sample.metadata.seat,
        rng: createRng('nn-policy'),
        params: {} as never,
        policyId: policy.id,
        draftInfo: sample.draftInfo,
      }),
    ).toThrow(/空候选/);
  });
});
