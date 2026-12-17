/** Export human BC samples from replay frames + actions.
 *
 * Usage:
 *   npx tsx --tsconfig tsconfig.runtime.json scripts/export-bc.ts --db /var/lib/bgx/bgx.db --sudo \
 *     [--out data/bc/human-samples.jsonl] [--limit N] [--match ID]
 *   npx tsx --tsconfig tsconfig.runtime.json scripts/export-bc.ts \
 *     --dir /tmp/cov-all [--out data/bc/human-samples.jsonl] [--limit N] [--match ID]
 *
 * `--db` streams one match at a time from the production SQLite database
 * (full DB export without a multi-hundred-MB hex dump directory on disk);
 * `--dir` keeps the old local-dump mode. Each sample is one JSONL line:
 * metadata, phase, view, draftInfo, candidates, humanAction, humanIndex,
 * matchKind, forced. Summary counters are written to <out>.summary.json.
 */
import fs from 'node:fs';
import path from 'node:path';
import { readEngineLock } from '../src/contract/engine-lock.js';
import {
  exportBcMatch,
  splitForMatch,
  type BcDumpAction,
  type BcDumpFrame,
  type BcExportSummary,
  type BcSplit,
} from '../src/training/bc-export.js';
import {
  assertMatchId,
  createSqliteRunner,
  listReplayMatchIds,
  loadReplayMatch,
} from '../src/training/replay-db.js';

function arg(name: string, fallback?: string): string | undefined {
  const index = process.argv.indexOf(`--${name}`);
  if (index >= 0) {
    const value = process.argv[index + 1];
    if (value !== undefined && !value.startsWith('--')) return value;
  }
  return fallback;
}

interface LoadedMatch {
  readonly actions: readonly BcDumpAction[];
  readonly frames: readonly BcDumpFrame[];
}

async function writeChunk(stream: fs.WriteStream, chunk: string): Promise<void> {
  if (chunk.length === 0) return;
  await new Promise<void>((resolve, reject) => {
    const onError = (error: Error) => {
      stream.off('error', onError);
      reject(error);
    };
    stream.once('error', onError);
    stream.write(chunk, (error) => {
      stream.off('error', onError);
      if (error) reject(error);
      else resolve();
    });
  });
}

async function main(): Promise<void> {
  const dbPath = arg('db');
  const useSudo = process.argv.includes('--sudo');
  const outPath = path.resolve(arg('out', 'data/bc/human-samples.jsonl')!);
  const lockPath = arg('lock', 'engine.lock.json')!;
  const limitArg = arg('limit');
  const limit = limitArg === undefined ? Infinity : Number(limitArg);
  const onlyMatch = arg('match');
  if (limitArg !== undefined && (!Number.isFinite(limit) || limit <= 0)) {
    throw new Error(`--limit 必须是正数：${limitArg}`);
  }
  if (onlyMatch !== undefined) assertMatchId(onlyMatch);

  const lock = await readEngineLock(lockPath);
  const engineFingerprint = lock.distTreeSha256;

  let matchIds: string[];
  let loadMatch: (matchId: string) => LoadedMatch;
  if (dbPath) {
    const runner = createSqliteRunner(dbPath, { sudo: useSudo });
    matchIds = listReplayMatchIds(runner)
      .filter((id) => !onlyMatch || id === onlyMatch)
      .slice(0, limit);
    loadMatch = (id) => loadReplayMatch(runner, id);
  } else {
    const dir = arg('dir', '/tmp/cov-all')!;
    const files = fs
      .readdirSync(dir)
      .filter((name) => name.endsWith('.actions.json'))
      .sort()
      .filter((name) => !onlyMatch || name === `${onlyMatch}.actions.json`)
      .slice(0, limit);
    if (files.length === 0) throw new Error(`目录里没有可导出的 actions 文件：${dir}`);
    matchIds = files.map((file) => file.replace(/\.actions\.json$/, ''));
    loadMatch = (matchId) => {
      const actions = JSON.parse(
        fs.readFileSync(path.join(dir, `${matchId}.actions.json`), 'utf8') || '[]',
      ) as BcDumpAction[];
      const frameFile = path.join(dir, `${matchId}.frames.json`);
      const frames = fs.existsSync(frameFile)
        ? (JSON.parse(fs.readFileSync(frameFile, 'utf8') || '[]') as BcDumpFrame[])
        : [];
      return { actions, frames };
    };
  }
  if (matchIds.length === 0) throw new Error('没有可导出的对局');

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, '');

  const totals = {
    matches: 0,
    actions: 0,
    samples: 0,
    exact: 0,
    paymentOnly: 0,
    forced: 0,
    skippedBadPayload: 0,
    skippedNonDecision: 0,
    skippedNoFrame: 0,
    skippedBadCandidates: 0,
    byPhase: {} as Record<string, number>,
    bySplit: { train: 0, val: 0 } as Record<BcSplit, number>,
    byPlayerCount: {} as Record<string, number>,
  };
  const matchSummaries: Array<BcExportSummary & { split: BcSplit }> = [];

  const stream = fs.createWriteStream(outPath, { flags: 'a' });
  try {
    for (const matchId of matchIds) {
      const loaded = loadMatch(matchId);
      const result = exportBcMatch({
        matchId,
        engineFingerprint,
        frames: loaded.frames,
        actions: loaded.actions,
      });
      const { samples, summary } = result;

      const chunk = samples.map((sample) => `${JSON.stringify(sample)}\n`).join('');
      await writeChunk(stream, chunk);

      totals.matches += 1;
      totals.actions += summary.actions;
      totals.samples += summary.samples;
      totals.exact += summary.exact;
      totals.paymentOnly += summary.paymentOnly;
      totals.forced += summary.forced;
      totals.skippedBadPayload += summary.skippedBadPayload;
      totals.skippedNonDecision += summary.skippedNonDecision;
      totals.skippedNoFrame += summary.skippedNoFrame;
      totals.skippedBadCandidates += summary.skippedBadCandidates;
      for (const [phase, count] of Object.entries(summary.byPhase)) {
        totals.byPhase[phase] = (totals.byPhase[phase] ?? 0) + count;
      }
      for (const sample of samples) {
        totals.bySplit[sample.metadata.split] += 1;
        const key = String(sample.metadata.playerCount);
        totals.byPlayerCount[key] = (totals.byPlayerCount[key] ?? 0) + 1;
      }
      matchSummaries.push({ ...summary, split: splitForMatch(matchId) });
    }
  } finally {
    await new Promise<void>((resolve) => {
      if (stream.destroyed) {
        resolve();
        return;
      }
      stream.end(() => resolve());
    });
  }

  const report = {
    out: outPath,
    engineFingerprint,
    generatedAt: new Date().toISOString(),
    totals,
    matches: matchSummaries,
  };
  fs.writeFileSync(`${outPath}.summary.json`, `${JSON.stringify(report, null, 2)}\n`);
  console.log(JSON.stringify({ out: outPath, engineFingerprint, totals }, null, 2));
}

main().catch((error: unknown) => {
  console.error(error instanceof Error ? error.stack ?? error.message : String(error));
  process.exitCode = 1;
});
