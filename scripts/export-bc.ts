/** Export human BC samples from dumped replay frames + actions.
 *
 * Usage:
 *   npx tsx --tsconfig tsconfig.runtime.json scripts/export-bc.ts \
 *     --dir /tmp/cov-all [--out data/bc/human-samples.jsonl] [--limit N] [--match ID]
 *
 * Each sample is one JSONL line: metadata, phase, view, draftInfo, candidates,
 * humanAction, humanIndex, matchKind, forced. Summary counters are written to
 * <out>.summary.json.
 */
import fs from 'node:fs';
import path from 'node:path';
import { readEngineLock } from '../src/contract/engine-lock.js';
import {
  exportBcMatch,
  type BcDumpAction,
  type BcDumpFrame,
  type BcExportSummary,
} from '../src/training/bc-export.js';

function arg(name: string, fallback?: string): string | undefined {
  const index = process.argv.indexOf(`--${name}`);
  if (index >= 0) {
    const value = process.argv[index + 1];
    if (value !== undefined && !value.startsWith('--')) return value;
  }
  return fallback;
}

async function main(): Promise<void> {
  const dir = arg('dir', '/tmp/cov-all')!;
  const outPath = path.resolve(arg('out', 'data/bc/human-samples.jsonl')!);
  const lockPath = arg('lock', 'engine.lock.json')!;
  const limitArg = arg('limit');
  const limit = limitArg === undefined ? Infinity : Number(limitArg);
  const onlyMatch = arg('match');
  if (!Number.isFinite(limit) || limit <= 0) throw new Error(`--limit 必须是正数：${limitArg}`);

  const lock = await readEngineLock(lockPath);
  const engineFingerprint = lock.distTreeSha256;
  const files = fs
    .readdirSync(dir)
    .filter((name) => name.endsWith('.actions.json'))
    .sort()
    .filter((name) => !onlyMatch || name === `${onlyMatch}.actions.json`)
    .slice(0, limit);
  if (files.length === 0) throw new Error(`目录里没有可导出的 actions 文件：${dir}`);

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
  };
  const matchSummaries: BcExportSummary[] = [];

  for (const file of files) {
    const matchId = file.replace(/\.actions\.json$/, '');
    const actions = JSON.parse(
      fs.readFileSync(path.join(dir, file), 'utf8') || '[]',
    ) as BcDumpAction[];
    const frameFile = path.join(dir, `${matchId}.frames.json`);
    const frames = fs.existsSync(frameFile)
      ? (JSON.parse(fs.readFileSync(frameFile, 'utf8') || '[]') as BcDumpFrame[])
      : [];
    const result = exportBcMatch({ matchId, engineFingerprint, frames, actions });
    const { samples, summary } = result;

    if (samples.length > 0) {
      await new Promise<void>((resolve, reject) => {
        const stream = fs.createWriteStream(outPath, { flags: 'a' });
        stream.on('error', reject);
        for (const sample of samples) stream.write(`${JSON.stringify(sample)}\n`);
        stream.end(() => resolve());
      });
    }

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
    matchSummaries.push(summary);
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
