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
import {
  buildNnModelFile,
  createNnModel,
  createRandomNnModelWeights,
  nnModelContextFromState,
  nnModelParameterCount,
  nnModelParamSpec,
  parseNnModelFile,
  type NnModelOutput,
} from '../src/nn/model.js';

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
  expect(phases.has('draft')).toBe(true);
  expect(phases.has('play')).toBe(true);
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

function firstDiff(a: unknown, b: unknown, tolerance: number, path = '$'): string | null {
  if (typeof a === 'number' && typeof b === 'number') {
    if (Number.isNaN(a) && Number.isNaN(b)) return null;
    return Math.abs(a - b) <= tolerance ? null : `${path}: ${a} vs ${b}`;
  }
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return `${path}.length: ${a.length} vs ${b.length}`;
    for (let i = 0; i < a.length; i += 1) {
      const diff = firstDiff(a[i], b[i], tolerance, `${path}[${i}]`);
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
      const diff = firstDiff(aRecord[key], bRecord[key], tolerance, `${path}.${key}`);
      if (diff !== null) return diff;
    }
    return null;
  }
  return a === b ? null : `${path}: ${JSON.stringify(a)} vs ${JSON.stringify(b)}`;
}

describe('M1 神经网络模型：结构与权重文件', () => {
  it('参数表形状合法、无重名，参数计数与文件打包一致', () => {
    const spec = nnModelParamSpec();
    const names = new Set(spec.map((entry) => entry.name));
    expect(names.size).toBe(spec.length);
    let manual = 0;
    for (const entry of spec) {
      expect(entry.shape.every((size) => Number.isInteger(size) && size > 0)).toBe(true);
      manual += entry.shape.reduce((product, size) => product * size, 1);
    }
    expect(nnModelParameterCount()).toBe(manual);
    expect(nnModelParameterCount()).toBe(229_932);

    const weights = createRandomNnModelWeights('nn-model-spec');
    const file = buildNnModelFile(weights, { note: 'test' });
    expect(file.version).toBe(1);
    expect(file.cardPoolHash).toBe(nnCardTable().cardPoolHash);
    expect(file.config.parameterCount).toBe(manual);
    const parsed = parseNnModelFile(JSON.parse(JSON.stringify(file)));
    expect(parsed.cardPoolHash).toBe(file.cardPoolHash);
    expect(parsed.metadata).toEqual({ note: 'test' });
    expect(createNnModel(parsed.parameters).parameterCount).toBe(manual);
  });

  it('拒绝 cardPoolHash 不一致或形状不匹配的权重文件', () => {
    const weights = createRandomNnModelWeights('nn-model-bad');
    const file = buildNnModelFile(weights);
    expect(() => parseNnModelFile({ ...file, cardPoolHash: 'nope' })).toThrow(/cardPoolHash/);
    const broken = JSON.parse(JSON.stringify(file)) as ReturnType<typeof buildNnModelFile>;
    broken.parameters['card_merge.weight']!.shape = [1, 1];
    expect(() => parseNnModelFile(broken)).toThrow();
  });

  it('对编码样本前向：输出形状固定，省略 context 与显式派生一致', () => {
    const shapeSamples = collectFixtureSamples('nn-model-shape', 40);
    const sample = shapeSamples.find((entry) => entry.view.phase === 'play') ?? shapeSamples[0]!;
    const encoded = encodeTs(sample);
    const model = createNnModel(createRandomNnModelWeights('nn-model-shape'));
    const context = nnModelContextFromState(encoded.state);
    const explicit = model.forward({
      state: encoded.state,
      actions: encoded.actions,
      context,
    });
    const implicit = model.forward({ state: encoded.state, actions: encoded.actions });
    expect(explicit.state).toHaveLength(128);
    expect(explicit.scores).toHaveLength(encoded.actions.length);
    expect(explicit.actionEmbeddings).toHaveLength(encoded.actions.length);
    expect(explicit.deltas).toHaveLength(encoded.actions.length);
    expect(explicit.terminalScoreParts).toHaveLength(5);
    expect(explicit.value).toBeTypeOf('number');
    expect(Number.isFinite(explicit.value)).toBe(true);
    expect(explicit.scores.every((score) => Number.isFinite(score))).toBe(true);
    expect(firstDiff(explicit, implicit, 1e-12)).toBeNull();
  });
});

const SYNTHETIC_REGIONS = [
  'hand',
  'self_played',
  'opp_played',
  'draft_pack',
  'drafted',
  'library',
  'otus',
] as const;

function randomVector(rng: ReturnType<typeof createRng>, length: number): number[] {
  return Array.from({ length }, () => rng.next() * 1.0 - 0.5);
}

function syntheticCase(rng: ReturnType<typeof createRng>, cardCount: number) {
  const state = {
    cardTokens: Array.from({ length: cardCount }, () => ({
      region: SYNTHETIC_REGIONS[rng.int(SYNTHETIC_REGIONS.length)]!,
      owner: rng.int(3),
      cardIndex: 1 + rng.int(95),
      known: rng.next() < 0.7,
      uid: 1000 + rng.int(100000),
      static: randomVector(rng, 20),
      dynamic: randomVector(rng, 16),
    })),
    playerTokens: Array.from({ length: 2 + 2 * rng.int(2) }, (_, seat) => ({
      seat,
      features: randomVector(rng, 16),
    })),
    globalFeatures: randomVector(rng, 64),
    diceTokens: Array.from({ length: rng.int(6) }, (_, index) => ({
      dieId: index,
      features: randomVector(rng, 12),
    })),
    historyTokens: Array.from({ length: rng.int(9) }, () => ({
      features: randomVector(rng, 16),
    })),
    choiceContext: randomVector(rng, 16),
  };
  const actionCount = 1 + rng.int(8);
  const actions = Array.from({ length: actionCount }, () => {
    const referenceCount = rng.int(4);
    const cardRefs = Array.from({ length: referenceCount }, () => rng.int(cardCount));
    return {
      type: `type-${rng.int(21)}`,
      typeIndex: rng.int(21),
      cardRefs,
      params: randomVector(rng, 24),
      phi: randomVector(rng, 16),
    };
  });
  const context = { seasonIndex: rng.int(4), phaseIndex: rng.int(4) };
  return { state, actions, context };
}

describe('M1 神经网络模型：TS 与 Python 参考实现对拍', () => {
  it('随机 A2 局面逐字段一致（误差 <= 1e-5）', () => {
    const allSamples = collectFixtureSamples('nn-model-parity', 40);
    const draftSamples = allSamples.filter((entry) => entry.view.phase === 'draft').slice(0, 3);
    const playSamples = allSamples.filter((entry) => entry.view.phase === 'play').slice(0, 3);
    const samples = [...draftSamples, ...playSamples];
    expect(samples.length).toBeGreaterThanOrEqual(4);
    const table = nnCardTable();
    const weights = createRandomNnModelWeights('nn-model-parity');
    const model = createNnModel(weights);
    const cases = samples.map((sample) => {
      const encoded = encodeTs(sample);
      const context = nnModelContextFromState(encoded.state);
      const output = model.forward({
        state: encoded.state,
        actions: encoded.actions,
        context,
      });
      return {
        id: sample.id,
        input: { state: encoded.state, actions: encoded.actions, context },
        output,
      };
    });

    const dir = mkdtempSync(join(tmpdir(), 'nn-model-parity-'));
    try {
      const fixturePath = join(dir, 'fixture.json');
      const outputPath = join(dir, 'out.json');
      writeFileSync(
        fixturePath,
        JSON.stringify({
          cardTable: table,
          weights: { parameters: weights },
          cases: cases.map((entry) => ({ id: entry.id, ...entry.input })),
        }),
      );
      execFileSync(
        'python3',
        ['scripts/nn_model_ref.py', '--input', fixturePath, '--output', outputPath],
        { cwd: process.cwd(), stdio: 'pipe' },
      );
      const pyOutput = JSON.parse(readFileSync(outputPath, 'utf8')) as {
        cardTableHash: string;
        results: { id: string; output: NnModelOutput }[];
      };
      expect(pyOutput.cardTableHash).toBe(table.cardPoolHash);
      expect(pyOutput.results).toHaveLength(cases.length);
      const diffs: string[] = [];
      for (let index = 0; index < cases.length; index += 1) {
        const ts = cases[index]!;
        const py = pyOutput.results[index]!;
        expect(py.id).toBe(ts.id);
        const diff = firstDiff(ts.output, py.output, 1e-5);
        if (diff !== null) {
          diffs.push(`case ${ts.id}: ${diff}`);
          if (diffs.length >= 5) break;
        }
      }
      expect(diffs).toEqual([]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 240_000);

  it('100 组随机合成输入逐字段一致（误差 <= 1e-5）', () => {
    const rng = createRng('nn-model-synthetic-parity');
    const table = nnCardTable();
    const weights = createRandomNnModelWeights('nn-model-synthetic-parity');
    const model = createNnModel(weights);
    const cases = Array.from({ length: 100 }, (_, index) => {
      const generated = syntheticCase(rng, 1 + rng.int(30));
      const output = model.forward(generated);
      return { id: `synthetic-${index}`, ...generated, output };
    });

    const dir = mkdtempSync(join(tmpdir(), 'nn-model-synthetic-'));
    try {
      const fixturePath = join(dir, 'fixture.json');
      const outputPath = join(dir, 'out.json');
      writeFileSync(
        fixturePath,
        JSON.stringify({
          cardTable: table,
          weights: { parameters: weights },
          cases: cases.map((entry) => ({
            id: entry.id,
            state: entry.state,
            actions: entry.actions,
            context: entry.context,
          })),
        }),
      );
      execFileSync(
        'python3',
        ['scripts/nn_model_ref.py', '--input', fixturePath, '--output', outputPath],
        { cwd: process.cwd(), stdio: 'pipe' },
      );
      const pyOutput = JSON.parse(readFileSync(outputPath, 'utf8')) as {
        cardTableHash: string;
        results: { id: string; output: NnModelOutput }[];
      };
      expect(pyOutput.cardTableHash).toBe(table.cardPoolHash);
      expect(pyOutput.results).toHaveLength(cases.length);
      const diffs: string[] = [];
      for (let index = 0; index < cases.length; index += 1) {
        const ts = cases[index]!;
        const py = pyOutput.results[index]!;
        expect(py.id).toBe(ts.id);
        const diff = firstDiff(ts.output, py.output, 1e-5);
        if (diff !== null) {
          diffs.push(`case ${ts.id}: ${diff}`);
          if (diffs.length >= 5) break;
        }
      }
      expect(diffs).toEqual([]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 240_000);
});
