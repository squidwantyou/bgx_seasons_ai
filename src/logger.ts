/**
 * 结构化日志：一行一个 JSON 对象，写 stdout/stderr。
 *
 * 训练服由 systemd 收集日志，不引入 pino 等额外依赖；测试可注入 sink。
 */
import { describeError } from './errors.js';
import type { LogLevel } from './types.js';

export type LogFields = Record<string, unknown>;
export type LogSink = (line: string) => void;

export interface Logger {
  debug(message: string, fields?: LogFields): void;
  info(message: string, fields?: LogFields): void;
  warn(message: string, fields?: LogFields): void;
  error(message: string, fields?: LogFields): void;
  child(fields: LogFields): Logger;
}

export interface LoggerOptions {
  readonly level?: LogLevel;
  readonly sink?: LogSink;
  readonly base?: LogFields;
  /** 测试注入固定时钟 */
  readonly now?: () => Date;
}

const LEVEL_WEIGHT: Record<LogLevel, number> = {
  debug: 10,
  info: 20,
  warn: 30,
  error: 40,
};

/** JSON.stringify 的循环引用保护：WeakSet 记录当前路径上的对象。 */
function safeStringify(value: unknown): string {
  const seen = new WeakSet<object>();
  return JSON.stringify(value, (_key, inner: unknown) => {
    if (typeof inner === 'bigint') return inner.toString();
    if (inner instanceof Error) return describeError(inner);
    if (typeof inner === 'object' && inner !== null) {
      if (seen.has(inner)) return '[Circular]';
      seen.add(inner);
    }
    return inner;
  });
}

function normalizeFields(fields: LogFields | undefined): LogFields {
  if (fields === undefined) return {};
  const out: LogFields = {};
  for (const [key, value] of Object.entries(fields)) {
    out[key] = value instanceof Error ? describeError(value) : value;
  }
  return out;
}

export function createLogger(options: LoggerOptions = {}): Logger {
  const level = options.level ?? 'info';
  const threshold = LEVEL_WEIGHT[level];
  const sink: LogSink = options.sink ?? ((line) => process.stdout.write(`${line}\n`));
  const now = options.now ?? (() => new Date());
  const base = options.base ?? {};

  const build = (childBase: LogFields): Logger => {
    const emit = (entryLevel: LogLevel, message: string, fields?: LogFields): void => {
      if (LEVEL_WEIGHT[entryLevel] < threshold) return;
      const record: LogFields = {
        ts: now().toISOString(),
        level: entryLevel,
        msg: message,
        ...childBase,
        ...normalizeFields(fields),
      };
      sink(safeStringify(record));
    };
    return {
      debug: (message, fields) => emit('debug', message, fields),
      info: (message, fields) => emit('info', message, fields),
      warn: (message, fields) => emit('warn', message, fields),
      error: (message, fields) => emit('error', message, fields),
      child: (fields) => build({ ...childBase, ...fields }),
    };
  };

  return build(base);
}

/** 测试/脚本用：把日志收集进数组。 */
export function memoryLogger(level: LogLevel = 'debug'): { logger: Logger; lines: string[] } {
  const lines: string[] = [];
  const logger = createLogger({ level, sink: (line) => lines.push(line) });
  return { logger, lines };
}
