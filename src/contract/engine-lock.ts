/**
 * 引擎锁：把“我们验证过的上游规则版本”钉死。
 *
 * - engineSha256：dist/server/engine.js 的内容哈希（SPEC 要求）
 * - protocolSha256：dist/protocol/seasons.js 的内容哈希（SPEC 要求）
 * - distTreeSha256：整个 dist 下所有 .js/.json 的树哈希（更严格，覆盖规则/卡表）
 * - commit：记录上游 git HEAD，仅作诊断；以哈希为准，文档提交不会造成 drift
 *
 * 校验失败一律抛 EngineDriftError / 返回 problems，绝不“带病运行”。
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFile, readdir, stat, writeFile } from 'node:fs/promises';
import { join, relative, sep } from 'node:path';
import { z } from 'zod';
import { AppError, EngineDriftError } from '../errors.js';

export const engineLockSchema = z.object({
  schemaVersion: z.literal(1),
  game: z.literal('seasons'),
  packageVersion: z.string().min(1),
  commit: z
    .string()
    .regex(/^[0-9a-f]{7,40}$/)
    .nullable(),
  engineSha256: z.string().regex(/^[0-9a-f]{64}$/),
  protocolSha256: z.string().regex(/^[0-9a-f]{64}$/),
  distTreeSha256: z.string().regex(/^[0-9a-f]{64}$/),
  lockedAt: z.string().datetime(),
  notes: z.string().optional(),
});

export type EngineLock = z.infer<typeof engineLockSchema>;

export interface LockVerdict {
  readonly ok: boolean;
  readonly problems: readonly string[];
  readonly warnings: readonly string[];
  readonly lock: EngineLock;
  readonly actual: EngineLock;
}

const HASHED_EXTENSIONS = ['.js', '.mjs', '.cjs', '.json'];

async function sha256File(path: string): Promise<string> {
  const buffer = await readFile(path);
  return createHash('sha256').update(buffer).digest('hex');
}

/** 递归列出 dist 下参与哈希的文件（相对路径，posix 分隔符，排序）。 */
async function listHashedFiles(root: string): Promise<string[]> {
  const out: string[] = [];
  const walk = async (dir: string): Promise<void> => {
    const entries = await readdir(dir, { withFileTypes: true });
    for (const entry of entries) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) {
        await walk(full);
      } else if (entry.isFile() && HASHED_EXTENSIONS.some((ext) => entry.name.endsWith(ext))) {
        out.push(relative(root, full).split(sep).join('/'));
      }
    }
  };
  await walk(root);
  return out.sort();
}

export async function hashDistTree(distDir: string): Promise<string> {
  const files = await listHashedFiles(distDir);
  if (files.length === 0) {
    throw new AppError('ERR_ENGINE_MISSING', `dist 目录里没有可哈希文件：${distDir}`);
  }
  const hash = createHash('sha256');
  for (const rel of files) {
    const fileHash = await sha256File(join(distDir, rel));
    hash.update(`${rel}\0${fileHash}\n`);
  }
  return hash.digest('hex');
}

async function readPackageVersion(engineDir: string): Promise<string> {
  const path = join(engineDir, 'package.json');
  let raw: string;
  try {
    raw = await readFile(path, 'utf8');
  } catch {
    throw new AppError('ERR_ENGINE_MISSING', `读不到引擎 package.json：${path}`, { path });
  }
  const parsed: unknown = JSON.parse(raw);
  if (typeof parsed !== 'object' || parsed === null) {
    throw new AppError('ERR_ENGINE_MISSING', `引擎 package.json 结构异常：${path}`, { path });
  }
  const record = parsed as Record<string, unknown>;
  if (record['name'] !== '@bgx/seasons') {
    throw new AppError('ERR_ENGINE_MISSING', `引擎目录不是 @bgx/seasons：${engineDir}`, {
      actualName: record['name'],
    });
  }
  const version = record['version'];
  if (typeof version !== 'string' || version.length === 0) {
    throw new AppError('ERR_ENGINE_MISSING', `引擎 package.json 缺少 version：${path}`, { path });
  }
  return version;
}

function readCommit(engineDir: string): string | null {
  try {
    const out = execFileSync('git', ['-C', engineDir, 'rev-parse', 'HEAD'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
    }).trim();
    return /^[0-9a-f]{40}$/.test(out) ? out : null;
  } catch {
    return null;
  }
}

async function assertExists(path: string, label: string): Promise<void> {
  try {
    const info = await stat(path);
    if (!info.isFile()) throw new Error('not a file');
  } catch {
    throw new AppError('ERR_ENGINE_MISSING', `缺少引擎文件（${label}）：${path}`, { path, label });
  }
}

export async function computeEngineLock(
  engineDir: string,
  options: { readonly lockedAt?: string } = {},
): Promise<EngineLock> {
  const engineJs = join(engineDir, 'dist/server/engine.js');
  const protocolJs = join(engineDir, 'dist/protocol/seasons.js');
  await assertExists(engineJs, 'engine');
  await assertExists(protocolJs, 'protocol');
  const [packageVersion, engineSha256, protocolSha256, distTreeSha256] = await Promise.all([
    readPackageVersion(engineDir),
    sha256File(engineJs),
    sha256File(protocolJs),
    hashDistTree(join(engineDir, 'dist')),
  ]);
  return {
    schemaVersion: 1,
    game: 'seasons',
    packageVersion,
    commit: readCommit(engineDir),
    engineSha256,
    protocolSha256,
    distTreeSha256,
    lockedAt: options.lockedAt ?? new Date().toISOString(),
  };
}

export async function readEngineLock(path: string): Promise<EngineLock> {
  let raw: string;
  try {
    raw = await readFile(path, 'utf8');
  } catch {
    throw new AppError('ERR_IO', `读不到引擎锁：${path}（先运行 pnpm check:engine:write）`, { path });
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch {
    throw new AppError('ERR_IO', `引擎锁不是合法 JSON：${path}`, { path });
  }
  const result = engineLockSchema.safeParse(parsed);
  if (!result.success) {
    throw new AppError('ERR_IO', `引擎锁结构非法：${path}`, result.error.flatten());
  }
  return result.data;
}

export async function writeEngineLock(path: string, lock: EngineLock): Promise<void> {
  await writeFile(path, `${JSON.stringify(lock, null, 2)}\n`, 'utf8');
}

export async function verifyEngineLock(
  lock: EngineLock,
  engineDir: string,
): Promise<LockVerdict> {
  const actual = await computeEngineLock(engineDir, { lockedAt: lock.lockedAt });
  const problems: string[] = [];
  const warnings: string[] = [];
  if (lock.game !== actual.game) {
    problems.push(`game 不一致：锁 ${lock.game}，实际 ${actual.game}`);
  }
  if (lock.packageVersion !== actual.packageVersion) {
    problems.push(`版本不一致：锁 ${lock.packageVersion}，实际 ${actual.packageVersion}`);
  }
  if (lock.engineSha256 !== actual.engineSha256) {
    problems.push(`dist/server/engine.js 哈希不一致`);
  }
  if (lock.protocolSha256 !== actual.protocolSha256) {
    problems.push(`dist/protocol/seasons.js 哈希不一致`);
  }
  if (lock.distTreeSha256 !== actual.distTreeSha256) {
    problems.push(`dist 树哈希不一致（规则/卡表可能已变）`);
  }
  if (lock.commit !== actual.commit) {
    warnings.push(`上游 commit 已变：锁 ${lock.commit ?? 'null'} → 实际 ${actual.commit ?? 'null'}`);
  }
  return {
    ok: problems.length === 0,
    problems,
    warnings,
    lock,
    actual,
  };
}

/** 校验并把 drift 变成异常；返回实际锁供日志使用。 */
export async function assertEngineLock(lockPath: string, engineDir: string): Promise<EngineLock> {
  const lock = await readEngineLock(lockPath);
  const verdict = await verifyEngineLock(lock, engineDir);
  if (!verdict.ok) {
    throw new EngineDriftError(
      `引擎与 engine.lock.json 不一致，拒绝启动：${verdict.problems.join('；')}`,
      { problems: verdict.problems, warnings: verdict.warnings, engineDir },
    );
  }
  return verdict.actual;
}
