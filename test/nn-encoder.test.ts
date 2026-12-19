import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vitest';
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { seasons, type SeasonsState } from '@bgx/seasons/server/engine';

import { createRng } from '../src/rng.js';
import { actorOf } from '../src/engine/actor.js';
import { generateCandidatesV2 } from '../src/policy/candidates-v2.js';
import { computePhiRule } from '../src/nn/phi-rule.js';
import { DraftKnowledgeBook, type FairDraftInfo } from '../src/policy/draft-info.js';
import { nnCardTable } from '../src/nn/card-table.js';
import { encodeSample, type NnEncodedSample } from '../src/nn/encoder.js';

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
  let sawDraftKnowledge = false;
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
      if (
        draftInfo.knownOpponentPicks.length > 0 ||
        draftInfo.knownDraftRemovals.length > 0
      ) {
        sawDraftKnowledge = true;
      }
      const candidates = generateCandidatesV2(view, actor);
      if (candidates.length === 0) break;
      // 每 3 步留一个局面，最多 6 个候选动作；所有候选都过 computePhiRule。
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
  // 确保 draft 与 play 两种阶段都覆盖到。
  expect(phases.has('draft')).toBe(true);
  expect(phases.has('play')).toBe(true);
  expect(sawDraftKnowledge).toBe(true);
  return samples;
}

function encodeTs(sample: FixtureSample): NnEncodedSample {
  return encodeSample({
    view: sample.view,
    seat: sample.seat,
    candidates: sample.actions.map((entry) => ({ action: entry.action, phi: entry.phi })),
    draftInfo: sample.draftInfo,
  });
}

function firstDiff(a: unknown, b: unknown, path = '$'): string | null {
  if (typeof a === 'number' && typeof b === 'number') {
    if (Number.isNaN(a) && Number.isNaN(b)) return null;
    return Math.abs(a - b) <= 1e-9 ? null : `${path}: ${a} vs ${b}`;
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return `${path}.length: ${a.length} vs ${b.length}`;
    for (let i = 0; i < a.length; i += 1) {
      const diff = firstDiff(a[i], b[i], `${path}[${i}]`);
      if (diff !== null) return diff;
    }
    return null;
  }
  if (a !== null && b !== null && typeof a === 'object' && typeof b === 'object') {
    const aRecord = a as Record<string, unknown>;
    const bRecord = b as Record<string, unknown>;
    const aKeys = Object.keys(aRecord).sort();
    const bKeys = Object.keys(bRecord).sort();
    if (aKeys.join(',') !== bKeys.join(',')) {
      return `${path} keys: [${aKeys.join(',')}] vs [${bKeys.join(',')}]`;
    }
    for (const key of aKeys) {
      const diff = firstDiff(aRecord[key], bRecord[key], `${path}.${key}`);
      if (diff !== null) return diff;
    }
    return null;
  }
  return a === b ? null : `${path}: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`;
}

describe('M1 token encoder：TS 与 Python 镜像对拍', () => {
  it('随机 A2 局面（含 draft/play/choice）逐字段一致', () => {
    const samples = collectFixtureSamples('nn-encoder-parity', 40);
    const table = nnCardTable();
    const tsResults = samples.map((sample) => ({ id: sample.id, sample: encodeTs(sample) }));

    // 形状契约。
    for (const result of tsResults) {
      expect(result.sample.state.globalFeatures).toHaveLength(64);
      expect(result.sample.state.choiceContext).toHaveLength(16);
      for (const token of result.sample.state.cardTokens) {
        expect(token.static).toHaveLength(20);
        expect(token.dynamic).toHaveLength(16);
      }
      for (const player of result.sample.state.playerTokens) {
        expect(player.features).toHaveLength(16);
      }
      for (const action of result.sample.actions) {
        expect(action.params).toHaveLength(24);
        expect(action.phi).toHaveLength(16);
      }
    }

    const dir = mkdtempSync(join(tmpdir(), 'nn-parity-'));
    try {
      const fixturePath = join(dir, 'fixture.json');
      const outputPath = join(dir, 'out.json');
      writeFileSync(
        fixturePath,
        JSON.stringify({
          cardTable: table,
          samples: samples.map((sample) => ({
            id: sample.id,
            view: sample.view,
            seat: sample.seat,
            draftInfo: sample.draftInfo,
            actions: sample.actions,
          })),
        }),
      );
      execFileSync(
        'python3',
        ['scripts/nn_encoder.py', '--input', fixturePath, '--output', outputPath],
        { cwd: process.cwd(), stdio: 'pipe' },
      );
      const pyOutput = JSON.parse(readFileSync(outputPath, 'utf8')) as {
        cardTableHash: string;
        results: { id: string; sample: NnEncodedSample }[];
      };
      expect(pyOutput.cardTableHash).toBe(table.cardPoolHash);
      expect(pyOutput.results).toHaveLength(tsResults.length);
      const diffs: string[] = [];
      for (let i = 0; i < tsResults.length; i += 1) {
        const ts = tsResults[i]!;
        const py = pyOutput.results[i]!;
        expect(py.id).toBe(ts.id);
        const diff = firstDiff(ts.sample, py.sample);
        if (diff !== null) {
          diffs.push(`sample ${ts.id}: ${diff}`);
          if (diffs.length >= 5) break;
        }
      }
      expect(diffs).toEqual([]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 180_000);
});
