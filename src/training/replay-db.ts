/**
 * Read replay frames + actions straight from the BGX SQLite database.
 *
 * The export CLI used to require a manually dumped directory of JSON files.
 * For a full-database BC export we stream one match at a time from sqlite3 so
 * no hex-encoded snapshot directory has to live on disk (the snapshots alone
 * are ~190 MB compressed / ~2x as hex text).
 *
 * The runner is injectable so the SQL/row parsing is unit-testable without a
 * database.
 */
import { spawnSync } from 'node:child_process';
import type { BcDumpAction, BcDumpFrame } from './bc-export.js';

export interface ReplayDbMatch {
  readonly matchId: string;
  readonly actions: readonly BcDumpAction[];
  readonly frames: readonly BcDumpFrame[];
}

export type SqliteRunner = (sql: string) => string;

export interface SqliteRunnerOptions {
  readonly sudo?: boolean;
  readonly sqliteBin?: string;
  readonly maxBufferBytes?: number;
}

const MATCH_ID = /^[A-Za-z0-9_-]{1,64}$/;

/** Match ids end up inside SQL and CLI arguments; only accept the known alphabet. */
export function assertMatchId(matchId: string): string {
  if (!MATCH_ID.test(matchId)) {
    throw new Error(`非法 match id: ${JSON.stringify(matchId)}`);
  }
  return matchId;
}

/** Parse `sqlite3 -json` output; an empty result is printed as nothing at all. */
export function parseSqliteJsonRows<T>(stdout: string): T[] {
  const text = stdout.trim();
  if (text.length === 0) return [];
  const parsed = JSON.parse(text) as unknown;
  if (!Array.isArray(parsed)) {
    throw new Error('sqlite3 -json 输出不是 JSON 数组');
  }
  return parsed as T[];
}

export function createSqliteRunner(dbPath: string, options: SqliteRunnerOptions = {}): SqliteRunner {
  const sqliteBin = options.sqliteBin ?? 'sqlite3';
  const maxBuffer = options.maxBufferBytes ?? 256 * 1024 * 1024;
  return (sql: string): string => {
    const args = options.sudo
      ? ['-n', sqliteBin, '-json', dbPath, sql]
      : ['-json', dbPath, sql];
    const result = spawnSync(options.sudo ? 'sudo' : sqliteBin, args, {
      encoding: 'utf8',
      maxBuffer,
    });
    if (result.error) throw result.error;
    if (result.status !== 0) {
      throw new Error(
        `sqlite3 失败（exit ${result.status ?? 'null'}）: ${(result.stderr ?? '').trim()}`,
      );
    }
    return result.stdout ?? '';
  };
}

/** Seasons matches that have both recorded actions and replay frames. */
export function listReplayMatchIds(run: SqliteRunner, gameId = 'seasons'): string[] {
  if (!/^[a-z0-9_-]+$/.test(gameId)) throw new Error(`非法 game id: ${gameId}`);
  const rows = parseSqliteJsonRows<{ id?: unknown }>(
    run(
      `select m.id as id from matches m
       where m.game_id = '${gameId}'
         and exists (select 1 from match_actions a where a.match_id = m.id)
         and exists (select 1 from match_replay_frames f where f.match_id = m.id)
       order by m.created_at, m.id;`,
    ),
  );
  return rows.map((row) => {
    if (typeof row.id !== 'string') throw new Error('matches 行缺少字符串 id');
    return assertMatchId(row.id);
  });
}

export function loadReplayMatch(run: SqliteRunner, matchId: string): ReplayDbMatch {
  const id = assertMatchId(matchId);
  const rawActions = parseSqliteJsonRows<Record<string, unknown>>(
    run(`select seq, seat, payload from match_actions where match_id = '${id}' order by seq;`),
  );
  const actions: BcDumpAction[] = rawActions.map((row) => {
    if (
      typeof row.seq !== 'number' ||
      typeof row.seat !== 'number' ||
      typeof row.payload !== 'string'
    ) {
      throw new Error(`match ${id} 的 action 行字段类型不对`);
    }
    return { seq: row.seq, seat: row.seat, payload: row.payload };
  });
  const rawFrames = parseSqliteJsonRows<Record<string, unknown>>(
    run(
      `select state_seq, hex(snapshot) as snap from match_replay_frames
       where match_id = '${id}' order by state_seq;`,
    ),
  );
  const frames: BcDumpFrame[] = rawFrames.map((row) => {
    if (typeof row.state_seq !== 'number' || typeof row.snap !== 'string') {
      throw new Error(`match ${id} 的 frame 行字段类型不对`);
    }
    return { state_seq: row.state_seq, snap: row.snap };
  });
  return { matchId: id, actions, frames };
}
