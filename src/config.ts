/**
 * 配置全部来自环境变量，缺省值面向本机训练服。
 *
 * 训练数据目录（BGX_AI_DATA_DIR）与引擎目录（BGX_ENGINE_DIR）分离：
 * 前者可写，后者只读；账号/cookie 只落在数据目录里，绝不进 git。
 */
import { homedir } from 'node:os';
import { isAbsolute, resolve } from 'node:path';
import { z } from 'zod';
import { AppError } from './errors.js';
import type { LogLevel, Mode } from './types.js';

const DEFAULT_DATA_DIR = '/var/lib/bgx-seasons-ai';
const DEFAULT_ENGINE_DIR = '/home/squid/DSH_workspace/bgx_seasons';

const envSchema = z.object({
  BGX_AI_MODE: z.enum(['a2', 'a1']).default('a2'),
  BGX_URL: z.string().url().default('http://127.0.0.1:8787'),
  BGX_ENGINE_DIR: z.string().min(1).default(DEFAULT_ENGINE_DIR),
  BGX_AI_DATA_DIR: z.string().min(1).default(DEFAULT_DATA_DIR),
  BGX_AI_POLICY_DIR: z.string().min(1).optional(),
  BGX_AI_ACCOUNTS_FILE: z.string().min(1).optional(),
  BGX_AI_COOKIE_DIR: z.string().min(1).optional(),
  BGX_AI_LOG_LEVEL: z.enum(['debug', 'info', 'warn', 'error']).default('info'),
  BGX_AI_A2_MAX_STEPS: z.coerce.number().int().positive().max(1_000_000).default(20_000),
  BGX_AI_SOCKET_TIMEOUT_MS: z.coerce.number().int().positive().max(300_000).default(15_000),
});

export interface AppConfig {
  readonly mode: Mode;
  readonly bgxUrl: string;
  readonly engineDir: string;
  readonly dataDir: string;
  /** 策略参数 JSON 所在目录（按游戏/人数分目录） */
  readonly policyDir: string;
  /** A1 账号文件；默认 <data>/accounts/seasons-2p.json */
  readonly accountsFile: string;
  /** A1 cookie 目录；默认 <data>/cookies */
  readonly cookieDir: string;
  readonly logLevel: LogLevel;
  readonly a2: {
    readonly maxSteps: number;
  };
  readonly a1: {
    readonly socketTimeoutMs: number;
  };
}

function expandHome(path: string): string {
  if (path === '~') return homedir();
  if (path.startsWith('~/')) return resolve(homedir(), path.slice(2));
  return path;
}

function absolute(path: string, cwd: string): string {
  const expanded = expandHome(path);
  return isAbsolute(expanded) ? expanded : resolve(cwd, expanded);
}

export interface LoadConfigOptions {
  readonly cwd?: string;
}

export function loadConfig(
  env: NodeJS.ProcessEnv = process.env,
  options: LoadConfigOptions = {},
): AppConfig {
  const parsed = envSchema.safeParse(env);
  if (!parsed.success) {
    throw new AppError('ERR_CONFIG', '环境变量配置非法', parsed.error.flatten());
  }
  const raw = parsed.data;
  const cwd = options.cwd ?? process.cwd();
  const dataDir = absolute(raw.BGX_AI_DATA_DIR, cwd);
  return Object.freeze({
    mode: raw.BGX_AI_MODE,
    bgxUrl: raw.BGX_URL.replace(/\/+$/, ''),
    engineDir: absolute(raw.BGX_ENGINE_DIR, cwd),
    dataDir,
    policyDir: absolute(raw.BGX_AI_POLICY_DIR ?? `${dataDir}/policies/seasons-2p`, cwd),
    accountsFile: absolute(
      raw.BGX_AI_ACCOUNTS_FILE ?? `${dataDir}/accounts/seasons-2p.json`,
      cwd,
    ),
    cookieDir: absolute(raw.BGX_AI_COOKIE_DIR ?? `${dataDir}/cookies`, cwd),
    logLevel: raw.BGX_AI_LOG_LEVEL,
    a2: Object.freeze({ maxSteps: raw.BGX_AI_A2_MAX_STEPS }),
    a1: Object.freeze({ socketTimeoutMs: raw.BGX_AI_SOCKET_TIMEOUT_MS }),
  });
}
