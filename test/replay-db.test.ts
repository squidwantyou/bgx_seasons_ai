import { describe, expect, it } from 'vitest';
import {
  assertMatchId,
  listReplayMatchIds,
  loadReplayMatch,
  parseSqliteJsonRows,
  type SqliteRunner,
} from '../src/training/replay-db.js';

describe('replay-db', () => {
  it('空输出当作空结果；非数组 JSON 报错', () => {
    expect(parseSqliteJsonRows('')).toEqual([]);
    expect(parseSqliteJsonRows('\n')).toEqual([]);
    expect(parseSqliteJsonRows('[{"id":"a"}]')).toEqual([{ id: 'a' }]);
    expect(() => parseSqliteJsonRows('{"id":"a"}')).toThrow('不是 JSON 数组');
  });

  it('只列出同时有 actions 与 frames 的 seasons 对局', () => {
    let seenSql = '';
    const runner: SqliteRunner = (sql) => {
      seenSql = sql;
      return JSON.stringify([{ id: 'NJ192tvq' }, { id: 'qiqJRpbx' }]);
    };
    expect(listReplayMatchIds(runner)).toEqual(['NJ192tvq', 'qiqJRpbx']);
    expect(seenSql).toContain("m.game_id = 'seasons'");
    expect(seenSql).toContain('match_actions');
    expect(seenSql).toContain('match_replay_frames');
  });

  it('读取单局 actions 与 hex frames', () => {
    const runner: SqliteRunner = (sql) => {
      if (sql.includes('from match_actions')) {
        return JSON.stringify([
          { seq: 0, seat: 1, payload: '{"type":"draft-pick","cardUid":1}' },
        ]);
      }
      return JSON.stringify([{ state_seq: 0, snap: 'ab' }]);
    };
    expect(loadReplayMatch(runner, 'match_1')).toEqual({
      matchId: 'match_1',
      actions: [{ seq: 0, seat: 1, payload: '{"type":"draft-pick","cardUid":1}' }],
      frames: [{ state_seq: 0, snap: 'ab' }],
    });
  });

  it('拒绝注入式 matchId 与字段类型不对的行', () => {
    expect(() => assertMatchId("x'; drop table matches;--")).toThrow();
    expect(() => assertMatchId('')).toThrow();
    const badActions: SqliteRunner = () =>
      JSON.stringify([{ seq: '0', seat: 0, payload: '{}' }]);
    expect(() => loadReplayMatch(badActions, 'm1')).toThrow('字段类型不对');
    const badFrames: SqliteRunner = (sql) =>
      sql.includes('from match_actions')
        ? '[]'
        : JSON.stringify([{ state_seq: 0, snap: 12 }]);
    expect(() => loadReplayMatch(badFrames, 'm1')).toThrow('字段类型不对');
  });
});
