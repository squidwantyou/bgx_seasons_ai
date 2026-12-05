/**
 * 汇总 arena metrics.jsonl（P8 长稳报告用）。
 *   pnpm soak:report --metrics data/soak/metrics.jsonl
 */
import { readFileSync } from 'node:fs';

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? String(process.argv[index + 1]) : fallback;
}

interface Batch {
  ts: string;
  batch: number;
  games: number;
  completed: number;
  failed: number;
  illegal: number;
  durationMs: number;
  rssMb: number;
  availableMb: number;
  dbBytes: number | null;
  prodHealthMs: number | null;
}

const path = arg('--metrics', 'data/arena/metrics.jsonl');
const lines = readFileSync(path, 'utf8')
  .split('\n')
  .filter((line) => line.trim().length > 0);
const batches: Batch[] = lines.map((line) => JSON.parse(line) as Batch);
if (batches.length === 0) throw new Error('metrics 为空');

const sum = (key: 'games' | 'completed' | 'failed' | 'illegal'): number =>
  batches.reduce((acc, batch) => acc + batch[key], 0);
const health = batches
  .map((batch) => batch.prodHealthMs)
  .filter((value): value is number => typeof value === 'number')
  .sort((a, b) => a - b);
const p95 = health.length === 0 ? null : health[Math.min(health.length - 1, Math.floor(health.length * 0.95))] ?? null;
const available = batches.map((batch) => batch.availableMb).filter((value) => value >= 0);
const db = batches.map((batch) => batch.dbBytes).filter((value): value is number => typeof value === 'number');
const first = batches[0];
const last = batches[batches.length - 1];

console.log(
  JSON.stringify(
    {
      path,
      batches: batches.length,
      from: first?.ts,
      to: last?.ts,
      durationMinutes:
        first && last ? Math.round((Date.parse(last.ts) - Date.parse(first.ts)) / 60_000) : 0,
      games: sum('games'),
      completed: sum('completed'),
      failed: sum('failed'),
      illegal: sum('illegal'),
      rssMaxMb: Math.max(...batches.map((batch) => batch.rssMb)),
      availableMinMb: available.length === 0 ? null : Math.min(...available),
      prodHealthP95Ms: p95,
      dbStartBytes: db[0] ?? null,
      dbEndBytes: db[db.length - 1] ?? null,
      dbGrowthBytes: db.length >= 2 ? (db[db.length - 1] ?? 0) - (db[0] ?? 0) : null,
    },
    null,
    2,
  ),
);
