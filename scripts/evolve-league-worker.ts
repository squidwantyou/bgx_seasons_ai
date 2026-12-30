/**
 * 联赛进化 worker：读一个 job JSON（一批 genome + 对手）+ seed，跑完写分数。
 *
 * 由 evolve-league 父进程通过 --worker-path 调起；单进程模式下父进程直接调用
 * league-batch，不需要这个入口。
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { evaluateLeagueBatch, type LeagueBatchJob } from '../src/evo/league-batch.js';

function arg(name: string): string {
  const index = process.argv.indexOf(name);
  const value = index >= 0 ? process.argv[index + 1] : undefined;
  if (!value) throw new Error(`缺少参数 ${name}`);
  return value;
}

const jobPath = arg('--job');
const outPath = arg('--out');
const job = JSON.parse(readFileSync(jobPath, 'utf8')) as LeagueBatchJob;
const scores = evaluateLeagueBatch(job);
writeFileSync(outPath, JSON.stringify(scores), { encoding: 'utf8' });
