/**
 * 本项目统一错误类型。
 *
 * 所有“可预期”的失败都带稳定 code，便于日志、重试策略与测试断言；
 * 未预期异常保持原样抛给调用方，由上层决定是否降级。
 */
export type AppErrorCode =
  | 'ERR_CONFIG'
  | 'ERR_ENGINE_DRIFT'
  | 'ERR_ENGINE_MISSING'
  | 'ERR_RULES'
  | 'ERR_UNKNOWN_CHOICE'
  | 'ERR_NO_CANDIDATES'
  | 'ERR_STEP_LIMIT'
  | 'ERR_REPLAY'
  | 'ERR_IO'
  | 'ERR_PROTOCOL';

export class AppError extends Error {
  readonly code: AppErrorCode;
  readonly details: unknown;

  constructor(code: AppErrorCode, message: string, details?: unknown) {
    super(message);
    this.name = 'AppError';
    this.code = code;
    this.details = details;
  }
}

/** 引擎 dist 与 engine.lock.json 不一致：拒绝运行，避免规则悄悄漂移。 */
export class EngineDriftError extends AppError {
  constructor(message: string, details?: unknown) {
    super('ERR_ENGINE_DRIFT', message, details);
    this.name = 'EngineDriftError';
  }
}

export class UnknownChoiceError extends AppError {
  constructor(message: string, details?: unknown) {
    super('ERR_UNKNOWN_CHOICE', message, details);
    this.name = 'UnknownChoiceError';
  }
}

/** 把一个未知异常压成日志友好的结构。 */
export function describeError(error: unknown): {
  name: string;
  message: string;
  code?: string;
  stack?: string;
  details?: unknown;
} {
  if (error instanceof AppError) {
    return {
      name: error.name,
      message: error.message,
      code: error.code,
      ...(error.stack === undefined ? {} : { stack: error.stack }),
      ...(error.details === undefined ? {} : { details: error.details }),
    };
  }
  if (error instanceof Error) {
    return {
      name: error.name,
      message: error.message,
      ...(error.stack === undefined ? {} : { stack: error.stack }),
    };
  }
  return { name: 'NonError', message: String(error) };
}
