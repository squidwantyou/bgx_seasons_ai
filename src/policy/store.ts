/**
 * 参数版本库：晋升/回滚/加载 current。
 *
 * 目录布局：
 *   <dir>/versions/<id>.json   参数快照（含引擎指纹、来源、指标）
 *   <dir>/current.json         当前指针（id + previous + 引擎指纹）
 *
 * 所有写入都走“同目录临时文件 + rename”，避免读到半个 JSON。
 * current 的引擎指纹与 engine.lock.json 不一致时拒绝加载（fail closed）。
 */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { z } from 'zod';
import { AppError } from '../errors.js';
import { stableStringify } from './candidates.js';
import { parseParams, seasonsParamsSchema, type SeasonsParams } from './params.js';

export interface EngineStamp {
  readonly package: string;
  readonly version: string;
  readonly commit: string | null;
  readonly engineSha256: string;
}

export interface PolicyVersionFile {
  readonly schema: 1;
  readonly id: string;
  readonly params: SeasonsParams;
  readonly createdAt: string;
  readonly source?: string | undefined;
  readonly engine: EngineStamp;
  readonly metrics?: unknown;
}

export interface CurrentPointer {
  readonly schema: 1;
  readonly id: string;
  readonly previous: string | null;
  readonly updatedAt: string;
  readonly updatedBy: string;
  readonly source?: string | undefined;
  readonly engine: EngineStamp;
}

export interface PromoteOptions {
  readonly engine: EngineStamp;
  readonly updatedBy?: string;
  readonly source?: string;
  readonly metrics?: unknown;
  readonly now?: Date;
}

export interface RollbackOptions {
  readonly engine: EngineStamp;
  readonly updatedBy?: string;
  readonly now?: Date;
}

const engineStampSchema = z
  .object({
    package: z.string().min(1),
    version: z.string().min(1),
    commit: z.string().nullable(),
    engineSha256: z.string().regex(/^[0-9a-f]{64}$/),
  })
  .strict();

const versionFileSchema = z
  .object({
    schema: z.literal(1),
    id: z.string().length(16),
    params: seasonsParamsSchema,
    createdAt: z.string().datetime(),
    source: z.string().optional(),
    engine: engineStampSchema,
    metrics: z.unknown().optional(),
  })
  .strict();

const currentSchema = z
  .object({
    schema: z.literal(1),
    id: z.string().length(16),
    previous: z.string().length(16).nullable(),
    updatedAt: z.string().datetime(),
    updatedBy: z.string().min(1),
    source: z.string().optional(),
    engine: engineStampSchema,
  })
  .strict();

export function paramsId(params: SeasonsParams): string {
  return createHash('sha256').update(stableStringify(params)).digest('hex').slice(0, 16);
}

function versionPath(dir: string, id: string): string {
  return join(dir, 'versions', `${id}.json`);
}

function currentPath(dir: string): string {
  return join(dir, 'current.json');
}

function writeJsonAtomic(path: string, value: unknown): void {
  mkdirSync(dirname(path), { recursive: true });
  const tmp = `${path}.tmp-${process.pid}-${Date.now()}`;
  writeFileSync(tmp, `${JSON.stringify(value, null, 2)}\n`, { mode: 0o600 });
  renameSync(tmp, path);
}

function readJson(path: string): unknown {
  try {
    return JSON.parse(readFileSync(path, 'utf8')) as unknown;
  } catch (error) {
    throw new AppError('ERR_IO', `无法读取 ${path}`, { cause: String(error) });
  }
}

function writeVersion(dir: string, params: SeasonsParams, options: PromoteOptions): PolicyVersionFile {
  const id = paramsId(params);
  const path = versionPath(dir, id);
  if (existsSync(path)) {
    const existing = versionFileSchema.parse(readJson(path));
    if (stableStringify(existing.params) !== stableStringify(params)) {
      throw new AppError('ERR_CONFIG', `参数版本冲突: ${id} 已存在且内容不同`, { path });
    }
    return existing;
  }
  const file: PolicyVersionFile = {
    schema: 1,
    id,
    params,
    createdAt: (options.now ?? new Date()).toISOString(),
    engine: options.engine,
    ...(options.source === undefined ? {} : { source: options.source }),
    ...(options.metrics === undefined ? {} : { metrics: options.metrics }),
  };
  writeJsonAtomic(path, file);
  return file;
}

export function readCurrent(dir: string): CurrentPointer | null {
  const path = currentPath(dir);
  if (!existsSync(path)) return null;
  return currentSchema.parse(readJson(path));
}

export function readVersion(dir: string, id: string): PolicyVersionFile {
  const path = versionPath(dir, id);
  if (!existsSync(path)) throw new AppError('ERR_CONFIG', `参数版本不存在: ${id}`, { path });
  const file = versionFileSchema.parse(readJson(path));
  if (file.id !== id || paramsId(file.params) !== id) {
    throw new AppError('ERR_CONFIG', `参数版本指纹不匹配: ${id}`, { path });
  }
  return file;
}

export function promote(dir: string, paramsInput: SeasonsParams, options: PromoteOptions): { id: string; previous: string | null } {
  const params = parseParams(paramsInput);
  const version = writeVersion(dir, params, options);
  const current = readCurrent(dir);
  const pointer: CurrentPointer = {
    schema: 1,
    id: version.id,
    previous: current?.id ?? null,
    updatedAt: (options.now ?? new Date()).toISOString(),
    updatedBy: options.updatedBy ?? 'promote',
    engine: options.engine,
    ...(options.source === undefined ? {} : { source: options.source }),
  };
  writeJsonAtomic(currentPath(dir), pointer);
  return { id: pointer.id, previous: pointer.previous };
}

export function rollback(dir: string, options: RollbackOptions): { id: string; previous: string | null } {
  const current = readCurrent(dir);
  if (!current) throw new AppError('ERR_CONFIG', '没有 current，无法回滚');
  if (!current.previous) throw new AppError('ERR_CONFIG', 'current 没有 previous，无法回滚');
  const target = readVersion(dir, current.previous);
  const pointer: CurrentPointer = {
    schema: 1,
    id: target.id,
    previous: current.id,
    updatedAt: (options.now ?? new Date()).toISOString(),
    updatedBy: options.updatedBy ?? 'rollback',
    engine: options.engine,
  };
  writeJsonAtomic(currentPath(dir), pointer);
  return { id: pointer.id, previous: pointer.previous };
}

export function loadCurrent(dir: string, engine?: EngineStamp): { pointer: CurrentPointer; version: PolicyVersionFile } {
  const pointer = readCurrent(dir);
  if (!pointer) throw new AppError('ERR_CONFIG', `没有 current.json: ${resolve(dir)}`);
  if (engine) {
    if (pointer.engine.engineSha256 !== engine.engineSha256 || pointer.engine.version !== engine.version) {
      throw new AppError('ERR_ENGINE_DRIFT', 'current 参数与当前引擎指纹不一致，拒绝加载', {
        promoted: pointer.engine,
        running: engine,
      });
    }
  }
  const version = readVersion(dir, pointer.id);
  return { pointer, version };
}
