import { mkdtempSync, readFileSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import type { MatchView } from '@bgx/protocol';
import type { SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import { CookieJar } from '../src/a1/cookies.js';
import { canAct } from '../src/a1/room.js';

function makeView(game: Partial<SeasonsGameView>, status: MatchView['status'] = 'active'): MatchView {
  return {
    matchId: 'm1',
    gameId: 'seasons',
    gameName: '四季物语',
    status,
    visibility: 'private',
    seq: 0,
    version: 1,
    players: [],
    hostId: 'u1',
    minPlayers: 2,
    maxPlayers: 2,
    expectedPlayers: 2,
    solo: false,
    options: {},
    you: { userId: 'u1', seat: 0, spectator: false },
    currentSeat: 0,
    winner: null,
    aborted: false,
    canResign: true,
    createdAt: 0,
    startedAt: null,
    endedAt: null,
    game: game as SeasonsGameView,
  };
}

describe('canAct', () => {
  it('waiting/finished 不行动', () => {
    expect(canAct(makeView({ phase: 'draft' }, 'waiting'), 0)).toBe(false);
    expect(canAct(makeView({ phase: 'draft' }, 'finished'), 0)).toBe(false);
  });

  it('pendingChoice 优先，只由 choosingSeat 行动', () => {
    const view = makeView({
      phase: 'play',
      turnOwner: 0,
      pendingChoice: { kind: 'card_pick', key: 'x', choosingSeat: 1, options: {} },
    });
    expect(canAct(view, 0)).toBe(false);
    expect(canAct(view, 1)).toBe(true);
  });

  it('draft 用 draftPickedThisRound（座位号）', () => {
    const view = makeView({ phase: 'draft', draftPickedThisRound: [0], turnOwner: null });
    expect(canAct(view, 0)).toBe(false);
    expect(canAct(view, 1)).toBe(true);
  });

  it('organize 用 organizeDone', () => {
    const view = makeView({
      phase: 'organize',
      players: [{ organizeDone: true }, { organizeDone: false }] as unknown as SeasonsGameView['players'],
      turnOwner: null,
    });
    expect(canAct(view, 0)).toBe(false);
    expect(canAct(view, 1)).toBe(true);
  });

  it('play 中 turnOwner 为 null 时看 currentPicker', () => {
    const view = makeView({ phase: 'play', turnOwner: null, currentPicker: 1 });
    expect(canAct(view, 0)).toBe(false);
    expect(canAct(view, 1)).toBe(true);
  });

  it('play 中普通回合看 turnOwner', () => {
    const view = makeView({ phase: 'play', turnOwner: 0, currentPicker: 0 });
    expect(canAct(view, 0)).toBe(true);
    expect(canAct(view, 1)).toBe(false);
  });
});

describe('CookieJar', () => {
  it('吸收 Set-Cookie 并始终按名字发送（忽略 Path）', () => {
    const jar = new CookieJar();
    jar.absorb(
      new Response(null, {
        headers: { 'set-cookie': 'bgx_sid=abc123; Path=/bgx; HttpOnly; SameSite=Lax' },
      }),
    );
    expect(jar.get('bgx_sid')).toBe('abc123');
    expect(jar.header()).toBe('bgx_sid=abc123');
  });

  it('落盘权限 600 且可读回', () => {
    const dir = mkdtempSync(join(tmpdir(), 'bgx-cookie-'));
    const path = join(dir, 'a.json');
    const jar = new CookieJar();
    jar.set('bgx_sid', 'xyz');
    jar.save(path);
    expect(JSON.parse(readFileSync(path, 'utf8'))).toEqual({ cookies: { bgx_sid: 'xyz' } });
    expect(statSync(path).mode & 0o777).toBe(0o600);
    expect(CookieJar.load(path).get('bgx_sid')).toBe('xyz');
  });

  it('Max-Age=0 删除 cookie', () => {
    const jar = new CookieJar();
    jar.set('bgx_sid', 'old');
    jar.absorb(new Response(null, { headers: { 'set-cookie': 'bgx_sid=; Max-Age=0; Path=/bgx' } }));
    expect(jar.get('bgx_sid')).toBeUndefined();
  });
});
