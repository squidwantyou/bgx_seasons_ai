/** 运行模式：A2 = 进程内自对弈；A1 = 真协议 socket 对局。 */
export type Mode = 'a2' | 'a1';

export type LogLevel = 'debug' | 'info' | 'warn' | 'error';

/** 一局对弈的唯一标识（A2 由运行器生成，A1 用服务端 matchId）。 */
export type GameId = string;

/** JSON 安全的标量/结构，用于参数、日志与存档。 */
export type JsonValue =
  | null
  | boolean
  | number
  | string
  | JsonValue[]
  | { [key: string]: JsonValue };

export interface PolicyRef {
  /** 如 heuristic-v1 */
  readonly id: string;
  /** 参数文件内容哈希（sha256 前 16 位），用于复盘定位 */
  readonly paramsHash: string;
}
