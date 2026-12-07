/**
 * A1/A2 parity：在同一批固定 view 上，A2 的决策与 A1 的 decideAction 必须给出相同动作；
 * 同时校验 canAct 对 actor 返回 true（draft/organize 允许多个行动者）。
 * 默认采样 500 个 view，一致率 <99% 或 canAct 失败时非零退出。
 */
import { mkdir, writeFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
import { dirname } from 'node:path';
import type { MatchView } from '@bgx/protocol';
import type { SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { runA2Game } from '../src/engine/a2.js';
import { canAct } from '../src/a1/room.js';
import { decideAction, type DecisionTrace } from '../src/policy/decide.js';
import { HeuristicPolicy } from '../src/policy/heuristic.js';
import { defaultParams, parseParams, type SeasonsParams } from '../src/policy/params.js';
import { stableStringify } from '../src/policy/candidates.js';

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? String(process.argv[index + 1]) : fallback;
}

function intArg(name: string, fallback: number): number {
  const value = Number(arg(name, String(fallback)));
  if (!Number.isInteger(value) || value < 1) throw new Error(`${name} 必须是正整数`);
  return value;
}

const samples = intArg('--samples', 500);
const games = intArg('--games', 30);
const seed = arg('--seed', 'parity');
const out = arg('--out', 'data/parity.json');
const paramsPath = arg('--params', '');
const params: SeasonsParams = paramsPath
  ? parseParams(JSON.parse(readFileSync(paramsPath, 'utf8')))
  : defaultParams();

function wrap(view: SeasonsGameView): MatchView {
  return {
    matchId: 'parity',
    gameId: 'seasons',
    gameName: '四季物语',
    status: 'active',
    visibility: 'private',
    seq: view.month,
    version: 0,
    players: [],
    hostId: 'p0',
    minPlayers: 2,
    maxPlayers: 2,
    expectedPlayers: 2,
    solo: false,
    options: {},
    you: { userId: 'p0', seat: 0, spectator: false },
    currentSeat: view.turnOwner ?? view.currentPicker ?? 0,
    winner: null,
    aborted: false,
    canResign: true,
    createdAt: 0,
    startedAt: null,
    endedAt: null,
    game: view,
  } as MatchView;
}

const traces: DecisionTrace[] = [];
const policy = new HeuristicPolicy();
for (let i = 0; i < games && traces.length < samples; i += 1) {
  runA2Game({
    seed: `${seed}:${i}`,
    policy,
    params,
    maxSteps: 5000,
    onDecision: (trace) => {
      if (traces.length < samples) traces.push(trace);
    },
  });
}

let agreements = 0;
let canActFailures = 0;
const mismatches: { seed: string; seq: number; actor: number; a2: string; a1: string }[] = [];
for (const trace of traces) {
  const replay = decideAction(trace.view, trace.actor, {
    policy,
    params,
    rngSeed: trace.rngSeed,
  });
  if (stableStringify(replay.decision.action) === stableStringify(trace.decision.action)) {
    agreements += 1;
  } else if (mismatches.length < 10) {
    mismatches.push({
      seed: trace.seed,
      seq: trace.seq,
      actor: trace.actor,
      a2: stableStringify(trace.decision.action),
      a1: stableStringify(replay.decision.action),
    });
  }
  if (!canAct(wrap(trace.view), trace.actor)) canActFailures += 1;
}

const rate = traces.length === 0 ? 0 : agreements / traces.length;
const payload = {
  seed,
  samples: traces.length,
  agreements,
  rate,
  canActFailures,
  pass: traces.length >= samples && rate >= 0.99 && canActFailures === 0,
  mismatches,
};
await mkdir(dirname(out), { recursive: true });
await writeFile(out, `${JSON.stringify(payload, null, 2)}\n`);
console.log(JSON.stringify({ ...payload, out }));
if (!payload.pass) process.exitCode = 1;
