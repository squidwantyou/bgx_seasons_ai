/**
 * 统计 A2 自对弈实际触发了哪些 pendingChoice / 动作类型，用于判断覆盖度。
 * 用法：tsx --tsconfig tsconfig.runtime.json scripts/a2-coverage.ts --games 300
 */
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { generateCandidates } from '../src/policy/candidates.js';
import { RandomLegalPolicy } from '../src/policy/random.js';
import { runA2Game } from '../src/engine/a2.js';

function numberArg(name: string, fallback: number): number {
  const index = process.argv.indexOf(name);
  if (index < 0) return fallback;
  const value = Number(process.argv[index + 1]);
  if (!Number.isInteger(value) || value < 1) throw new Error(`${name} 必须是正整数`);
  return value;
}

const games = numberArg('--games', 300);
const base = new RandomLegalPolicy();
const chosenTypes = new Map<string, number>();
const policy = {
  id: base.id,
  decide: (...args: Parameters<typeof base.decide>) => {
    const decision = base.decide(...args);
    chosenTypes.set(decision.action.type, (chosenTypes.get(decision.action.type) ?? 0) + 1);
    return decision;
  },
};
const choiceKinds = new Map<string, number>();
const choiceKeys = new Map<string, number>();
const actionTypes = new Map<string, number>();
const phases = new Map<string, number>();

const generator = (view: SeasonsGameView, seat: number): SeasonsAction[] => {
  const phase = view.pendingChoice ? `choice:${view.pendingChoice.kind}` : view.phase;
  phases.set(phase, (phases.get(phase) ?? 0) + 1);
  if (view.pendingChoice) {
    choiceKinds.set(view.pendingChoice.kind, (choiceKinds.get(view.pendingChoice.kind) ?? 0) + 1);
    const key = `${view.pendingChoice.kind}:${view.pendingChoice.key}`;
    choiceKeys.set(key, (choiceKeys.get(key) ?? 0) + 1);
  }
  const candidates = generateCandidates(view, seat);
  for (const action of candidates) {
    actionTypes.set(action.type, (actionTypes.get(action.type) ?? 0) + 1);
  }
  return candidates;
};

const startedAt = performance.now();
for (let i = 0; i < games; i += 1) {
  runA2Game({ seed: `coverage:${i}`, policy, maxSteps: 20_000, candidateGenerator: generator });
}

const sorted = (map: Map<string, number>): Record<string, number> =>
  Object.fromEntries([...map.entries()].sort((a, b) => b[1] - a[1]));

process.stdout.write(
  `${JSON.stringify(
    {
      games,
      durationMs: Math.round(performance.now() - startedAt),
      choiceKinds: sorted(choiceKinds),
      choiceKeys: sorted(choiceKeys),
      actionTypes: sorted(actionTypes),
      chosenTypes: sorted(chosenTypes),
      phases: sorted(phases),
    },
    null,
    2,
  )}\n`,
);
