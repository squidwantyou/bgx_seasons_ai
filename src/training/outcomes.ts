/**
 * 从 BGX SQLite 读取已结束四季对局的终局结果。
 *
 * 只取 `matches.state` 里的 `result`（分数/胜者），不读 replay frames；对局
 * 状态以 JSON 存放在本地库中，读取后逐项校验。没有 result 的局（中止/异常）
 * 直接跳过，不猜测结果。
 */
import { assertMatchId, parseSqliteJsonRows, type SqliteRunner } from './replay-db.js';

export interface MatchOutcome {
  readonly matchId: string;
  readonly scores: ReadonlyMap<number, number>;
  readonly winner: number | null;
  readonly draw: boolean;
}

function finiteScore(value: unknown, name: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new Error(`outcomes: ${name} 必须是有限数字`);
  }
  return value;
}

/** 解析一行 `id, result`（result 是 JSON 字符串）；无 result 返回 null。 */
export function parseMatchOutcomeRow(id: string, resultJson: unknown): MatchOutcome | null {
  const matchId = assertMatchId(id);
  if (resultJson === null || resultJson === undefined || resultJson === '') return null;
  let parsed: unknown;
  if (typeof resultJson === 'string') {
    parsed = JSON.parse(resultJson) as unknown;
  } else {
    parsed = resultJson;
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new Error(`outcomes: match ${matchId} 的 result 不是对象`);
  }
  const record = parsed as Record<string, unknown>;
  if (!Array.isArray(record['players'])) {
    throw new Error(`outcomes: match ${matchId} 缺少 players`);
  }
  const scores = new Map<number, number>();
  for (const rawPlayer of record['players']) {
    if (typeof rawPlayer !== 'object' || rawPlayer === null) {
      throw new Error(`outcomes: match ${matchId} 的 player 不是对象`);
    }
    const player = rawPlayer as Record<string, unknown>;
    if (typeof player['seat'] !== 'number' || !Number.isInteger(player['seat']) || player['seat'] < 0) {
      throw new Error(`outcomes: match ${matchId} 的 seat 非法`);
    }
    if (scores.has(player['seat'])) {
      throw new Error(`outcomes: match ${matchId} 的 seat ${player['seat']} 重复`);
    }
    scores.set(player['seat'], finiteScore(player['score'], `match ${matchId} seat ${player['seat']} score`));
  }
  if (scores.size < 2) return null;
  const winnerRaw = record['winner'];
  const winner =
    typeof winnerRaw === 'number' && Number.isInteger(winnerRaw) && scores.has(winnerRaw)
      ? winnerRaw
      : null;
  return {
    matchId,
    scores,
    winner,
    draw: record['draw'] === true,
  };
}

/** 查询所有已结束四季对局的 result；单局损坏会抛出错误而不是静默丢数据。 */
export function loadFinishedOutcomes(
  run: SqliteRunner,
  gameId = 'seasons',
): Map<string, MatchOutcome> {
  if (!/^[a-z0-9_-]+$/.test(gameId)) throw new Error(`非法 game id: ${gameId}`);
  const rows = parseSqliteJsonRows<Record<string, unknown>>(
    run(
      `select m.id as id, json_extract(m.state, '$.result') as result
       from matches m
       where m.game_id = '${gameId}' and m.status = 'finished'
       order by m.id;`,
    ),
  );
  const outcomes = new Map<string, MatchOutcome>();
  for (const row of rows) {
    if (typeof row['id'] !== 'string') throw new Error('outcomes: 行缺少字符串 id');
    const outcome = parseMatchOutcomeRow(row['id'], row['result']);
    if (outcome) outcomes.set(outcome.matchId, outcome);
  }
  return outcomes;
}
