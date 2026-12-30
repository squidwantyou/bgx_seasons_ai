/**
 * 系列验收：评估一个 genome 对全部历史已接受版本的逐对手胜率。
 *
 * 规则（2026-12-30, m01357）：每个系列对手独立跑 gamesPerOpponent 局，
 * 要求每个对手 `winRate >= minWinRate` 且 95% Wilson 下界 > 0.5。
 *
 * 例：
 *   pnpm exec tsx --tsconfig tsconfig.runtime.json scripts/evaluate-series.ts \
 *     --genome data/evolve-league/r4/champion.json \
 *     --series data/evolve-v3/champion.json,data/evolve-league-r2-champion.json \
 *     --games-per-opponent 2000 --seed-base 7000000 --min-win-rate 0.53
 */
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { HeuristicPolicyV3 } from '../src/policy/heuristic-v3.js';
import { evaluateGenomeV3 } from '../src/evo/evaluate.js';
import { loadStartGenome } from '../src/evo/evolve-v3.js';
import { seriesChecksOf } from '../src/evo/series.js';

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? String(process.argv[index + 1]) : fallback;
}

function intArg(name: string, fallback: number): number {
  const value = Number(arg(name, String(fallback)));
  if (!Number.isInteger(value) || value < 1) throw new Error(`${name} 必须是正整数`);
  return value;
}

const genomePath = arg('--genome', 'data/evolve-league/r4/champion.json');
const seriesPaths = arg('--series', '')
  .split(',')
  .map((item) => item.trim())
  .filter((item) => item.length > 0);
if (seriesPaths.length === 0) throw new Error('--series 至少需要一个对手 genome');
const gamesPerOpponent = intArg('--games-per-opponent', 2000);
const seedBase = Number(arg('--seed-base', '7000000'));
const maxSteps = intArg('--max-steps', 1000);
const minWinRate = Number(arg('--min-win-rate', '0.53'));
const out = arg('--out', '');

const candidate = loadStartGenome(genomePath);
const series = seriesPaths.map((path) => loadStartGenome(path));
const ids = series.map((genome) => genome.id);
if (new Set(ids).size !== ids.length) throw new Error(`系列对手重复：${ids.join(',')}`);
const opponents = series.map((genome) => ({
  name: genome.id,
  policy: new HeuristicPolicyV3(genome.params),
}));

const startedAt = performance.now();
const validation = evaluateGenomeV3(candidate, {
  games: gamesPerOpponent * series.length,
  seedBase,
  maxSteps,
  computeHashes: false,
  opponents,
});
const checks = seriesChecksOf(validation, ids, minWinRate);
const summary = {
  genome: candidate.id,
  gamesPerOpponent,
  seedBase,
  minWinRate,
  checks,
  passed: checks.every((check) => check.passed),
  validation: {
    games: validation.games,
    wins: validation.wins,
    losses: validation.losses,
    draws: validation.draws,
    failures: validation.failures,
    winRate: validation.winRate,
    avgMargin: validation.avgMargin,
  },
  durationMs: Math.round(performance.now() - startedAt),
};
if (out.length > 0) {
  await mkdir(dirname(out), { recursive: true });
  await writeFile(out, `${JSON.stringify(summary, null, 2)}\n`);
}
process.stdout.write(`${JSON.stringify(summary, null, 2)}\n`);
