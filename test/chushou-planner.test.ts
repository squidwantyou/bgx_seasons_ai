import { describe, expect, it } from 'vitest';
import type { SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { createSeasonsBrain, type SeasonsBrain } from '../src/chushou/engine-entry.js';
import { runA2Game } from '../src/engine/a2.js';
import { generateCandidates, stableStringify } from '../src/policy/candidates.js';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import { genomeV4FromV3 } from '../src/policy/schema4.js';
import { defaultGenomeV3Params } from '../src/policy/schema3.js';

interface Captured {
  readonly view: SeasonsGameView;
  readonly actor: number;
}

function capture(
  predicate: (view: SeasonsGameView, actor: number) => boolean,
): Captured | null {
  let found: Captured | null = null;
  const policy = new HeuristicPolicyV3(defaultGenomeV3Params());
  for (const seed of ['planner-entry:a', 'planner-entry:b', 'planner-entry:c']) {
    runA2Game({
      seed,
      policy,
      computeHashes: false,
      onDecision: (trace) => {
        if (found) return;
        if (predicate(trace.view, trace.actor)) found = { view: trace.view, actor: trace.actor };
      },
    });
    if (found) break;
  }
  return found;
}

function v4Brain(): SeasonsBrain {
  const genome = genomeV4FromV3(defaultGenomeV3Params(), {
    planner: { candidateLimit: 2, marginThreshold: 1000, playouts: 1, minMonth: 12, maxMonth: 35 },
  });
  return createSeasonsBrain({ id: genome.id, params: genome.params });
}

describe('chushou schema-4 brain (K=4 determinization vote)', () => {
  it('returns a legal candidate at a month>=12 play decision and is deterministic', () => {
    const captured = capture(
      (view, actor) =>
        view.phase === 'play' &&
        view.pendingChoice === null &&
        view.turnOwner === actor &&
        view.month >= 12,
    );
    expect(captured).not.toBeNull();
    const { view, actor } = captured!;
    const candidates = generateCandidates(view, actor);
    expect(candidates.length).toBeGreaterThan(1);
    const brain = v4Brain();
    const first = brain.decide(view, actor);
    const second = brain.decide(view, actor);
    expect(first).not.toBeNull();
    expect(stableStringify(first)).toBe(stableStringify(second));
    expect(candidates.some((candidate) => stableStringify(candidate) === stableStringify(first))).toBe(true);
  });

  it('falls back to the prior at a pending choice', () => {
    const captured = capture(
      (view, actor) =>
        view.phase === 'play' && view.pendingChoice !== null && view.pendingChoice.choosingSeat === actor,
    );
    expect(captured).not.toBeNull();
    const { view, actor } = captured!;
    const candidates = generateCandidates(view, actor);
    const brain = v4Brain();
    const action = brain.decide(view, actor);
    expect(action).not.toBeNull();
    expect(candidates.some((candidate) => stableStringify(candidate) === stableStringify(action))).toBe(true);
  });
});
