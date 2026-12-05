/**
 * A1 真协议 runner：注册/登录、建房、4 房并发、20 局验收。
 *
 * 只允许指向训练服（默认 127.0.0.1:8791）；生产 8787 必须显式 --allow-prod。
 */
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { loadConfig } from '../src/config.js';
import { assertEngineLock } from '../src/contract/engine-lock.js';
import { createLogger } from '../src/logger.js';
import { A1Client } from '../src/a1/client.js';
import { ensureAccountsFile, provisionAccount } from '../src/a1/accounts.js';
import { runArena } from '../src/a1/runner.js';
import { HeuristicPolicy } from '../src/policy/heuristic.js';
import { RandomLegalPolicy } from '../src/policy/random.js';
import { defaultParams, parseParams, type SeasonsParams } from '../src/policy/params.js';
import { loadCurrent, paramsId } from '../src/policy/store.js';
import { readFileSync } from 'node:fs';

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? String(process.argv[index + 1]) : fallback;
}

function intArg(name: string, fallback: number): number {
  const value = Number(arg(name, String(fallback)));
  if (!Number.isInteger(value) || value < 1) throw new Error(`${name} 必须是正整数`);
  return value;
}

const baseUrl = arg('--base-url', process.env.BGX_TRAIN_URL ?? 'http://127.0.0.1:8791').replace(/\/$/, '');
const allowProd = process.argv.includes('--allow-prod');
if (/127\.0\.0\.1:8787|localhost:8787/.test(baseUrl) && !allowProd) {
  throw new Error('拒绝连接生产 BGX（8787）；请用训练服 8791，或显式 --allow-prod');
}

const games = intArg('--games', 20);
const concurrency = intArg('--concurrency', 4);
const seed = arg('--seed', 'a1');
const accountsPath = arg('--accounts', 'data/accounts/a1.json');
const cookieDir = arg('--cookies', 'data/cookies');
const out = arg('--out', 'data/a1.json');
const policyName = arg('--policy', 'heuristic');
const paramsPath = arg('--params', '');
const policyDir = arg('--policy-dir', '');
const actionTimeoutMs = intArg('--timeout', 5000);
const watchdogMs = intArg('--watchdog', 45000);

const config = loadConfig(process.env, { cwd: process.cwd() });
const logger = createLogger({ level: config.logLevel, base: { component: 'a1' } });

const lock = await assertEngineLock(arg('--lock', 'engine.lock.json'), config.engineDir);
const engine = {
  package: '@bgx/seasons',
  version: lock.packageVersion,
  commit: lock.commit,
  engineSha256: lock.engineSha256,
};

const accounts = ensureAccountsFile(accountsPath, 8);
const current = policyDir ? loadCurrent(policyDir, engine) : null;
const params: SeasonsParams = paramsPath
  ? parseParams(JSON.parse(readFileSync(paramsPath, 'utf8')))
  : current?.version.params ?? defaultParams();
const policySource = paramsPath ? 'file' : current ? 'current' : 'default';

const clients: A1Client[] = [];
for (const account of accounts) {
  const provisioned = await provisionAccount(account, {
    baseUrl,
    cookieDir,
    timeoutMs: 15_000,
    onLog: (message, detail) => logger.info(message, detail ?? {}),
  });
  clients.push(new A1Client({ baseUrl, account, http: provisioned.http }));
}

const policy = policyName === 'random' ? new RandomLegalPolicy() : new HeuristicPolicy();
logger.info('policy.canary', {
  id: paramsId(params),
  source: policySource,
  policy: policy.id,
  engine: { version: engine.version, engineSha256: engine.engineSha256, commit: engine.commit },
  ...(current ? { previous: current.pointer.previous } : {}),
});
logger.info('arena.start', { baseUrl, games, concurrency, policy: policy.id, accounts: clients.length });

const summary = await runArena({
  clients,
  games,
  concurrency,
  seed,
  policy,
  params,
  actionTimeoutMs,
  watchdogMs,
  ...(process.argv.includes('--reconnect-after')
    ? { reconnectAfter: intArg('--reconnect-after', 30) }
    : {}),
  ...(process.argv.includes('--stall-after') ? { stallAfter: intArg('--stall-after', 20) } : {}),
  onGame: (index, result) => {
    logger.info('game.finished', {
      index,
      matchId: result.matchId,
      winner: result.winner,
      actions: result.actions,
      illegal: result.illegal,
      durationMs: result.durationMs,
    });
  },
  onError: (index, error) => logger.error('game.failed', { index, error: error.message }),
  ...(process.argv.includes('--debug')
    ? { debug: (index: number, event: string, detail?: Record<string, unknown>) => logger.info(`debug.${event}`, { index, ...detail }) }
    : {}),
});

const payload = {
  baseUrl,
  seed,
  policy: policy.id,
  games: summary.games,
  completed: summary.completed,
  failed: summary.failed,
  illegal: summary.illegal,
  winsBySeat: summary.winsBySeat,
  durationMs: summary.durationMs,
  failures: summary.failures,
  results: summary.results,
};
await mkdir(dirname(out), { recursive: true });
await writeFile(out, `${JSON.stringify(payload, null, 2)}\n`);
logger.info('arena.summary', {
  completed: summary.completed,
  failed: summary.failed,
  illegal: summary.illegal,
  winsBySeat: summary.winsBySeat,
  durationMs: summary.durationMs,
  out,
});
if (summary.failed > 0 || summary.illegal > 0) process.exitCode = 1;
