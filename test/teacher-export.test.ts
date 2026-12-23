import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { gunzipSync } from 'node:zlib';

import { describe, expect, it } from 'vitest';
import { seasons } from '@bgx/seasons/server/engine';

import { createRng } from '../src/rng.js';
import { actorOf } from '../src/engine/actor.js';
import { generateCandidatesV2 } from '../src/policy/candidates-v2.js';
import { fairDraftInfo } from '../src/policy/draft-info.js';
import type { DecisionTrace } from '../src/policy/decide.js';
import type { SeasonsAction } from '@bgx/seasons/protocol/seasons';
import { encodeBcShardRecord } from '../src/training/bc-shards.js';
import { buildTeacherSample, teacherSplit } from '../src/training/teacher-export.js';

function draftTrace(matchId: string): DecisionTrace {
  const state = seasons.setup(2, { pool: 'standard' }, createRng(`teacher-export:${matchId}`));
  const actor = actorOf(state);
  if (actor === null) throw new Error('no draft actor');
  const view = seasons.view(state, actor, true);
  const candidates = generateCandidatesV2(view, actor).map((entry) => entry.action);
  const index = 1;
  const action = candidates[index];
  if (action === undefined) throw new Error('not enough candidates');
  return {
    seed: matchId,
    seq: 0,
    actor,
    view,
    candidates,
    decision: { action, candidateIndex: index, score: 1 },
    rngSeed: matchId,
  };
}

describe('teacher self-play export', () => {
  it('builds a BC sample with an exact label and the requested split', () => {
    const trace = draftTrace('m-teacher');
    const draftInfo = fairDraftInfo(trace.actor, [trace.view]);
    const sample = buildTeacherSample(trace, draftInfo, {
      matchId: 'm-teacher',
      split: 'val',
      engineFingerprint: 'teacher:test',
    });
    expect(sample).not.toBeNull();
    expect(sample!.metadata.matchId).toBe('m-teacher');
    expect(sample!.metadata.split).toBe('val');
    expect(sample!.metadata.seat).toBe(trace.actor);
    expect(sample!.candidates).toBe(trace.candidates);
    expect(sample!.humanAction).toBe(trace.candidates[1]);
    expect(sample!.humanIndex).toBe(1);
    expect(sample!.matchKind).toBe('exact');
    expect(sample!.forced).toBe(false);
    const record = encodeBcShardRecord(sample!);
    expect(record.humanIndex).toBe(1);
    expect(record.matchKind).toBe('exact');
    expect(record.state.globalFeatures).toHaveLength(64);
    expect(record.actions[0]!.phi).toHaveLength(16);
  });

  it('skips bookkeeping actions and rejects a label that is not the candidate', () => {
    const trace = draftTrace('m-bookkeeping');
    const info = fairDraftInfo(trace.actor, [trace.view]);
    const meta = { matchId: 'm-b', split: 'train' as const, engineFingerprint: 'teacher:test' };
    const resign = { type: 'resign' } as SeasonsAction;
    const skipped = buildTeacherSample(
      {
        ...trace,
        candidates: [resign],
        decision: { action: resign, candidateIndex: 0, score: 0 },
      },
      info,
      meta,
    );
    expect(skipped).toBeNull();
    expect(() =>
      buildTeacherSample(
        {
          ...trace,
          decision: {
            action: trace.candidates[0]!,
            candidateIndex: 1,
            score: 0,
          },
        },
        info,
        meta,
      ),
    ).toThrow(/does not match candidate/);
  });

  it('assigns val every valEvery-th game', () => {
    expect(teacherSplit(0, 5)).toBe('train');
    expect(teacherSplit(4, 5)).toBe('val');
    expect(teacherSplit(5, 5)).toBe('train');
    expect(() => teacherSplit(0, 1)).toThrow(/valEvery/);
  });

  it('CLI writes train/val shards plus manifest in the bc shard contract', () => {
    const dir = mkdtempSync(join(tmpdir(), 'teacher-shards-'));
    try {
      execFileSync(
        'npx',
        [
          'tsx',
          '--tsconfig',
          'tsconfig.runtime.json',
          'scripts/export-teacher-shards.ts',
          '--games',
          '2',
          '--seed',
          'teacher-test',
          '--out',
          dir,
          '--val-every',
          '2',
          '--shard-size',
          '2000',
        ],
        { cwd: join(import.meta.dirname, '..'), stdio: 'pipe' },
      );
      const manifest = JSON.parse(readFileSync(join(dir, 'manifest.json'), 'utf8')) as {
        input: string;
        totals: { samples: number; matches: number };
        splits: Record<
          string,
          { samples: number; matches: number; shards: { file: string; samples: number; matches: number }[] }
        >;
      };
      expect(manifest.input).toContain('selfplay:heuristic-v3');
      expect(manifest.totals.matches).toBe(2);
      expect(manifest.splits['train']!.matches).toBe(1);
      expect(manifest.splits['val']!.matches).toBe(1);
      expect(manifest.totals.samples).toBeGreaterThan(100);
      const shard = manifest.splits['val']!.shards[0]!;
      const records = gunzipSync(readFileSync(join(dir, shard.file)))
        .toString('utf8')
        .trim()
        .split('\n')
        .map(
          (line) =>
            JSON.parse(line) as {
              matchId: string;
              split: string;
              matchKind: string;
              humanIndex: number;
              actions: unknown[];
            },
        );
      expect(records.length).toBe(shard.samples);
      expect(records.every((record) => record.split === 'val')).toBe(true);
      expect(records.every((record) => record.matchKind === 'exact')).toBe(true);
      expect(records.every((record) => record.matchId.startsWith('teacher-test:game:'))).toBe(true);
      expect(records.every((record) => record.humanIndex >= 0 && record.humanIndex < record.actions.length)).toBe(
        true,
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
