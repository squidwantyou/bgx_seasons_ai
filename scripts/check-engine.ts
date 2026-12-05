/**
 * 校验（或重新生成）engine.lock.json。
 *
 *   pnpm check:engine        校验，drift 时退出码 1
 *   pnpm check:engine:write  记录当前引擎哈希（升级上游后显式执行）
 */
import { resolve } from 'node:path';
import { loadConfig } from '../src/config.js';
import {
  computeEngineLock,
  readEngineLock,
  verifyEngineLock,
  writeEngineLock,
} from '../src/contract/engine-lock.js';
import { describeError } from '../src/errors.js';

const args = process.argv.slice(2);
const write = args.includes('--write');
const asJson = args.includes('--json');
const dirArg = args.find((arg) => arg.startsWith('--dir='));
const lockArg = args.find((arg) => arg.startsWith('--lock='));

const config = loadConfig();
const engineDir = dirArg === undefined ? config.engineDir : resolve(dirArg.slice('--dir='.length));
const lockPath =
  lockArg === undefined ? resolve(process.cwd(), 'engine.lock.json') : resolve(lockArg.slice('--lock='.length));

function print(line: string): void {
  process.stdout.write(`${line}\n`);
}

async function main(): Promise<void> {
  if (write) {
    const lock = await computeEngineLock(engineDir);
    await writeEngineLock(lockPath, lock);
    if (asJson) {
      print(JSON.stringify(lock, null, 2));
    } else {
      print(`已写入 ${lockPath}`);
      print(`  引擎：${engineDir}`);
      print(`  版本：${lock.packageVersion}  commit：${lock.commit ?? 'unknown'}`);
      print(`  engine.js   ${lock.engineSha256}`);
      print(`  seasons.js  ${lock.protocolSha256}`);
      print(`  dist 树     ${lock.distTreeSha256}`);
    }
    return;
  }

  const lock = await readEngineLock(lockPath);
  const verdict = await verifyEngineLock(lock, engineDir);
  if (asJson) {
    print(JSON.stringify({ ok: verdict.ok, problems: verdict.problems, warnings: verdict.warnings }, null, 2));
  } else {
    print(`引擎锁：${lockPath}`);
    print(`  引擎目录：${engineDir}`);
    print(`  版本：${lock.packageVersion}  commit：${lock.commit ?? 'unknown'}`);
    print(`  engine.js   ${lock.engineSha256}`);
    print(`  seasons.js  ${lock.protocolSha256}`);
    print(`  dist 树     ${lock.distTreeSha256}`);
    for (const warning of verdict.warnings) print(`  [warn] ${warning}`);
    if (verdict.ok) {
      print('结果：OK（引擎与锁一致）');
    } else {
      print('结果：DRIFT（拒绝运行）');
      for (const problem of verdict.problems) print(`  [drift] ${problem}`);
    }
  }
  if (!verdict.ok) process.exitCode = 1;
}

main().catch((error: unknown) => {
  const info = describeError(error);
  process.stderr.write(`check-engine 失败：${info.message}\n`);
  if (info.details !== undefined) process.stderr.write(`${JSON.stringify(info.details, null, 2)}\n`);
  process.exitCode = 1;
});
