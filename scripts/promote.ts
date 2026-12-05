/**
 * 参数晋升/回滚：
 *   pnpm promote --champion data/evo/champion.json --source evo
 *   pnpm promote --params data/params.json
 *   pnpm promote --rollback
 *
 * 只写 <policyDir>/versions 与 current.json；不动训练/生产进程。
 */
import { readFileSync } from 'node:fs';
import { loadConfig } from '../src/config.js';
import { loadEngineInfo } from '../src/evo/evolve.js';
import { parseParams, type SeasonsParams } from '../src/policy/params.js';
import { loadCurrent, promote, rollback } from '../src/policy/store.js';

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? String(process.argv[index + 1]) : fallback;
}

function readJson(path: string): unknown {
  return JSON.parse(readFileSync(path, 'utf8')) as unknown;
}

function paramsFromFile(path: string): SeasonsParams {
  const raw = readJson(path);
  if (raw && typeof raw === 'object' && 'params' in raw) {
    const nested = (raw as { params?: unknown }).params;
    const candidate =
      nested && typeof nested === 'object' && 'weights' in nested && 'thresholds' in nested
        ? { schema: 1, game: 'seasons', players: 2, policy: 'heuristic-v1', ...(nested as object) }
        : raw;
    return parseParams(candidate);
  }
  return parseParams(raw);
}

const config = loadConfig(process.env, { cwd: process.cwd() });
const dir = arg('--policy-dir', config.policyDir);
const engine = loadEngineInfo(arg('--lock', 'engine.lock.json'));
const updatedBy = arg('--updated-by', process.env.USER ?? 'unknown');

try {
  if (process.argv.includes('--rollback')) {
    const result = rollback(dir, { engine, updatedBy });
    const loaded = loadCurrent(dir, engine);
    console.log(JSON.stringify({ action: 'rollback', dir, ...result, policy: loaded.version.params.policy }));
  } else {
    const champion = arg('--champion', '');
    const paramsFile = arg('--params', '');
    if (!champion && !paramsFile) throw new Error('需要 --champion、--params 或 --rollback');
    const params = paramsFromFile(champion || paramsFile);
    const source = arg('--source', champion ? 'evolution-champion' : 'params-file');
    const metricsPath = arg('--metrics', '');
    const result = promote(dir, params, {
      engine,
      updatedBy,
      source,
      ...(metricsPath ? { metrics: readJson(metricsPath) } : {}),
    });
    console.log(JSON.stringify({ action: 'promote', dir, ...result, policy: params.policy, engine }));
  }
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}
