import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { loadConfig } from '../src/config.js';
import {
  computeEngineLock,
  readEngineLock,
  verifyEngineLock,
  writeEngineLock,
} from '../src/contract/engine-lock.js';

const engineDir = loadConfig().engineDir;
let lock: Awaited<ReturnType<typeof computeEngineLock>>;
let tmp: string;

beforeAll(async () => {
  lock = await computeEngineLock(engineDir);
  tmp = await mkdtemp(join(tmpdir(), 'bgx-lock-'));
});

afterAll(async () => {
  await rm(tmp, { recursive: true, force: true });
});

describe('engine lock', () => {
  it('当前引擎与自身重算结果一致', async () => {
    const verdict = await verifyEngineLock(lock, engineDir);
    expect(verdict.problems).toEqual([]);
    expect(verdict.ok).toBe(true);
  });

  it('锁文件可写可读且字段完整', async () => {
    const path = join(tmp, 'engine.lock.json');
    await writeEngineLock(path, lock);
    const read = await readEngineLock(path);
    expect(read).toEqual(lock);
    expect(read.distTreeSha256).toMatch(/^[0-9a-f]{64}$/);
  });

  it('任一哈希被篡改都会 drift', async () => {
    const tampered = { ...lock, distTreeSha256: '0'.repeat(64) };
    const verdict = await verifyEngineLock(tampered, engineDir);
    expect(verdict.ok).toBe(false);
    expect(verdict.problems.join('\n')).toMatch(/dist 树哈希不一致/);
  });

  it('版本被篡改会 drift', async () => {
    const tampered = { ...lock, packageVersion: '9.9.9' };
    const verdict = await verifyEngineLock(tampered, engineDir);
    expect(verdict.ok).toBe(false);
    expect(verdict.problems.join('\n')).toMatch(/版本不一致/);
  });
});
