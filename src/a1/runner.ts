/**
 * A1 并发调度：N 个 bot / concurrency 个房间。
 */
import type { SeasonsParams } from '../policy/params.js';
import type { SeasonsPolicy } from '../policy/types.js';
import type { A1Client } from './client.js';
import { A1Room, type A1GameResult } from './room.js';

export interface ArenaOptions {
  readonly clients: readonly A1Client[];
  readonly games: number;
  readonly concurrency: number;
  readonly seed: string;
  readonly policy: SeasonsPolicy;
  readonly params: SeasonsParams;
  readonly actionTimeoutMs?: number;
  readonly watchdogMs?: number;
  readonly reconnectAfter?: number;
  readonly stallAfter?: number;
  readonly onGame?: (index: number, result: A1GameResult) => void;
  readonly onError?: (index: number, error: Error) => void;
  readonly debug?: (index: number, event: string, detail?: Record<string, unknown>) => void;
}

export interface ArenaFailure {
  readonly index: number;
  readonly error: string;
}

export interface ArenaSummary {
  readonly games: number;
  readonly completed: number;
  readonly failed: number;
  readonly illegal: number;
  readonly winsBySeat: readonly number[];
  readonly results: readonly A1GameResult[];
  readonly failures: readonly ArenaFailure[];
  readonly durationMs: number;
}

export async function runArena(options: ArenaOptions): Promise<ArenaSummary> {
  const clients = options.clients;
  if (clients.length < 2) throw new Error('A1 至少需要 2 个账号');
  const startedAt = Date.now();
  const results: A1GameResult[] = [];
  const failures: ArenaFailure[] = [];
  let cursor = 0;

  const worker = async (workerIndex: number): Promise<void> => {
    for (;;) {
      const index = cursor;
      cursor += 1;
      if (index >= options.games) return;
      const pairCount = Math.floor(clients.length / 2);
      // 每个 worker 独占一对账号：同一账号的 socket 不会被两个房间同时替换/断开。
      const pair = workerIndex % pairCount;
      const host = clients[pair * 2];
      const guest = clients[pair * 2 + 1];
      if (!host || !guest) throw new Error('账号配对失败');
      const seed = `${options.seed}:${index}`;
      const room = new A1Room({
        host,
        guest,
        policy: options.policy,
        params: options.params,
        seed,
        ...(options.actionTimeoutMs === undefined ? {} : { actionTimeoutMs: options.actionTimeoutMs }),
        ...(options.watchdogMs === undefined ? {} : { watchdogMs: options.watchdogMs }),
        ...(options.reconnectAfter === undefined ? {} : { reconnectAfter: options.reconnectAfter }),
        ...(options.stallAfter === undefined ? {} : { stallAfter: options.stallAfter }),
        ...(options.debug === undefined
          ? {}
          : { debug: (event: string, detail?: Record<string, unknown>) => options.debug?.(index, event, detail) }),
      });
      try {
        const result = await room.play();
        results.push(result);
        options.onGame?.(index, result);
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        failures.push({ index, error: message });
        options.onError?.(index, error instanceof Error ? error : new Error(message));
      }
    }
  };

  const workers = Math.max(1, Math.min(options.concurrency, Math.floor(clients.length / 2), options.games));
  await Promise.all(Array.from({ length: workers }, (_, index) => worker(index)));

  const winsBySeat = [0, 0];
  for (const result of results) {
    if (result.winner === 0) winsBySeat[0] = (winsBySeat[0] ?? 0) + 1;
    if (result.winner === 1) winsBySeat[1] = (winsBySeat[1] ?? 0) + 1;
  }
  return {
    games: options.games,
    completed: results.length,
    failed: failures.length,
    illegal: results.reduce((total, result) => total + result.illegal, 0),
    winsBySeat,
    results,
    failures,
    durationMs: Date.now() - startedAt,
  };
}
