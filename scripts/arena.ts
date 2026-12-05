/**
 * P8 长稳 supervisor：8 bots / 4 房循环跑，输出指标 JSONL，按 RSS 上限自杀让 systemd 重启。
 *
 * 用法：
 *   pnpm arena --minutes 30 --seed arena --out-dir data/arena
 *   pnpm arena --minutes 0                # 常驻（systemd）
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { A1Client } from '../src/a1/client.js';
import { ensureAccountsFile, provisionAccount } from '../src/a1/accounts.js';
import { runArena } from '../src/a1/runner.js';
import { loadConfig } from '../src/config.js';
import { assertEngineLock } from '../src/contract/engine-lock.js';
import { createLogger } from '../src/logger.js';
import { HeuristicPolicy } from '../src/policy/heuristic.js';
import { defaultParams, parseParams, type SeasonsParams } from '../src/policy/params.js';
import { loadCurrent, paramsId } from '../src/policy/store.js';

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? String(process.argv[index + 1]) : fallback;
}

function intArg(name: string, fallback: number): number {
  const value = Number(arg(name, String(fallback)));
  if (!Number.isFinite(value) || value < 0) throw new Error(`${name} 必须是非负数字`);
  return value;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

const config = loadConfig(process.env, { cwd: process.cwd() });
const logger = createLogger({ level: config.logLevel, base: { component: 'arena' } });
const baseUrl = arg('--base-url', process.env.BGX_TRAIN_URL ?? 'http://127.0.0.1:8791').replace(/\/$/, '');
if (/127\.0\.0\.1:8787|localhost:8787/.test(baseUrl) && !process.argv.includes('--allow-prod')) {
  throw new Error('拒绝连接生产 BGX（8787）；训练服请用 8791');
}
const minutes = intArg('--minutes', 0);
const seed = arg('--seed', 'arena');
const outDir = arg('--out-dir', 'data/arena');
const accountsPath = arg('--accounts', 'data/accounts/a1.json');
const cookieDir = arg('--cookies', 'data/cookies');
const gamesPerBatch = intArg('--games-per-batch', 4);
const pauseMs = intArg('--pause-ms', 1000);
const rssLimitMb = intArg('--rss-limit-mb', 512);
const minAvailableMb = intArg('--min-available-mb', 300);
const prodHealthUrl = arg('--prod-health', 'http://127.0.0.1:8787/healthz');
const dbPath = arg('--db', '/var/lib/bgx-train/bgx.db');
const policyDir = arg('--policy-dir', '');
const paramsPath = arg('--params', '');

mkdirSync(outDir, { recursive: true });
const metricsPath = join(outDir, 'metrics.jsonl');
const statePath = join(outDir, 'state.json');
const lock = await assertEngineLock(arg('--lock', 'engine.lock.json'), config.engineDir);
const engine = {
  package: '@bgx/seasons',
  version: lock.packageVersion,
  commit: lock.commit,
  engineSha256: lock.engineSha256,
};
const current = policyDir ? loadCurrent(policyDir, engine) : null;
const params: SeasonsParams = paramsPath
  ? parseParams(JSON.parse(readFileSync(paramsPath, 'utf8')))
  : current?.version.params ?? defaultParams();
logger.info('policy.canary', {
  id: paramsId(params),
  source: paramsPath ? 'file' : current ? 'current' : 'default',
  engine: { version: engine.version, engineSha256: engine.engineSha256 },
  ...(current ? { previous: current.pointer.previous } : {}),
});

const accounts = ensureAccountsFile(accountsPath, 8);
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
const policy = new HeuristicPolicy();

let stopping = false;
const stop = (signal: string): void => {
  stopping = true;
  logger.info('arena.stopping', { signal });
};
process.on('SIGTERM', () => stop('SIGTERM'));
process.on('SIGINT', () => stop('SIGINT'));

function memAvailableMb(): number {
  try {
    const info = readFileSync('/proc/meminfo', 'utf8');
    const match = /MemAvailable:\s+(\d+) kB/.exec(info);
    return match?.[1] ? Math.round(Number(match[1]) / 1024) : -1;
  } catch {
    return -1;
  }
}

function dbBytes(): number | null {
  try {
    return statSync(dbPath).size;
  } catch {
    return null;
  }
}

async function prodHealthMs(): Promise<number | null> {
  const started = performance.now();
  try {
    const response = await fetch(prodHealthUrl, { signal: AbortSignal.timeout(2000) });
    return response.ok ? Math.round(performance.now() - started) : null;
  } catch {
    return null;
  }
}

let batch = 0;
try {
  if (existsSync(statePath)) {
    const state = JSON.parse(readFileSync(statePath, 'utf8')) as { batch?: unknown };
    if (typeof state.batch === 'number' && Number.isInteger(state.batch) && state.batch >= 0) batch = state.batch;
  }
} catch {
  batch = 0;
}

const startedAt = Date.now();
const deadline = minutes > 0 ? startedAt + minutes * 60_000 : Number.POSITIVE_INFINITY;
let completed = 0;
let failed = 0;
let illegal = 0;
let rssPeak = 0;

while (!stopping && Date.now() < deadline) {
  const summary = await runArena({
    clients,
    games: gamesPerBatch,
    concurrency: Math.min(4, gamesPerBatch),
    seed: `${seed}:${batch}`,
    policy,
    params,
    actionTimeoutMs: intArg('--timeout', 5000),
    watchdogMs: intArg('--watchdog', 45000),
  });
  completed += summary.completed;
  failed += summary.failed;
  illegal += summary.illegal;
  const rssMb = Math.round(process.memoryUsage().rss / 1024 / 1024);
  rssPeak = Math.max(rssPeak, rssMb);
  const available = memAvailableMb();
  const health = await prodHealthMs();
  const record = {
    ts: new Date().toISOString(),
    batch,
    games: summary.games,
    completed: summary.completed,
    failed: summary.failed,
    illegal: summary.illegal,
    winsBySeat: summary.winsBySeat,
    durationMs: summary.durationMs,
    rssMb,
    availableMb: available,
    dbBytes: dbBytes(),
    prodHealthMs: health,
  };
  appendFileSync(metricsPath, `${JSON.stringify(record)}\n`);
  logger.info('arena.batch', record);
  batch += 1;
  writeFileSync(statePath, `${JSON.stringify({ batch, updatedAt: new Date().toISOString() })}\n`, { mode: 0o600 });

  if (rssMb > rssLimitMb) {
    logger.error('arena.rss_limit', { rssMb, limit: rssLimitMb });
    process.exitCode = 1;
    break;
  }
  if (available >= 0 && available < minAvailableMb) {
    logger.warn('arena.low_memory', { availableMb: available, min: minAvailableMb });
    await sleep(60_000);
  } else {
    await sleep(pauseMs);
  }
}

const summary = {
  seed,
  batches: batch,
  completed,
  failed,
  illegal,
  rssPeakMb: rssPeak,
  minutes: Math.round((Date.now() - startedAt) / 60_000),
  metricsPath,
};
logger.info('arena.summary', summary);
if (failed > 0 || illegal > 0) process.exitCode = 1;
