/**
 * 一个 A1 房间：host + guest 两个 bot，走真实 HTTP + Socket.IO。
 *
 * 职责：建房/加入/开局、join、行动门控、actionId 幂等重发、错误重试、
 * 重连、watchdog。策略与候选生成与 A2 共用。
 */
import { createRng } from '../rng.js';
import type { SeasonsAction, SeasonsGameView } from '@bgx/seasons/protocol/seasons';
import type { MatchView } from '@bgx/protocol';
import { generateCandidates, stableStringify } from '../policy/candidates.js';
import type { SeasonsParams } from '../policy/params.js';
import type { PolicyDecision, SeasonsPolicy } from '../policy/types.js';
import type { A1Client } from './client.js';
import { HttpError } from './http.js';

export interface A1RoomOptions {
  readonly host: A1Client;
  readonly guest: A1Client;
  readonly policy: SeasonsPolicy;
  readonly params: SeasonsParams;
  readonly seed: string;
  readonly actionTimeoutMs?: number;
  readonly watchdogMs?: number;
  readonly startTimeoutMs?: number;
  readonly maxIllegal?: number;
  readonly reconnectAfter?: number;
  readonly stallAfter?: number;
  readonly debug?: (event: string, detail?: Record<string, unknown>) => void;
}

export interface A1GameResult {
  readonly matchId: string;
  readonly seed: string;
  readonly host: string;
  readonly guest: string;
  readonly winner: number | null;
  readonly aborted: boolean;
  readonly version: number;
  readonly actions: number;
  readonly illegal: number;
  readonly durationMs: number;
  readonly finishedAt: number;
}

interface ViewEnvelope {
  t: 'snapshot' | 'update';
  view: MatchView;
}

interface ErrorEnvelope {
  t: 'error';
  code: string;
  message: string;
  actionId?: string;
}

interface InFlight {
  readonly actionId: string;
  readonly action: SeasonsAction;
  readonly version: number;
  readonly sentAt: number;
  resends: number;
  timer: NodeJS.Timeout | null;
}

interface MatchSummaryResponse {
  match: { id: string };
}

const RETRYABLE_BAD_ACTION = new Set([
  'bad_action',
  'invalid_action',
  'invalid_choice',
  'invalid_payment',
  'cant_afford',
  'illegal_action',
]);

function gameOf(view: MatchView): SeasonsGameView | null {
  const game = view.game as SeasonsGameView | null;
  if (!game || typeof game !== 'object' || !('phase' in game)) return null;
  return game;
}

/**
 * 与 SPEC §6.4 / A2 actorOf 对齐的行动门控。
 */
export function canAct(view: MatchView, seat: number): boolean {
  if (view.status !== 'active') return false;
  const game = gameOf(view);
  if (!game) return false;
  if (game.pendingChoice) return game.pendingChoice.choosingSeat === seat;
  if (game.phase === 'draft') return !game.draftPickedThisRound.includes(seat);
  if (game.phase === 'organize') return !(game.players[seat]?.organizeDone ?? true);
  if (game.phase === 'play' && game.turnOwner === null) return game.currentPicker === seat;
  return game.turnOwner === seat;
}

function shorten(text: string): string {
  return text.length > 200 ? `${text.slice(0, 197)}...` : text;
}

export class A1Room {
  private readonly options: A1RoomOptions;
  private matchId = '';
  private hostSeat = 0;
  private guestSeat = 1;
  private view: MatchView | null = null;
  private lastVersion = -1;
  private lastViewAt = 0;
  private activeSeen = false;
  private startedAt = 0;
  private seq = 0;
  private inFlight: InFlight | null = null;
  private excluded = new Set<string>();
  private illegal = 0;
  private actionCount = 0;
  private finished = false;
  private watchTimer: NodeJS.Timeout | null = null;
  private readonly done: Promise<void>;
  private resolveDone!: () => void;
  private rejectDone!: (error: Error) => void;
  private failure: Error | null = null;
  private hasConnected = false;
  private reconnected = false;
  private stalled = false;

  constructor(options: A1RoomOptions) {
    this.options = options;
    this.done = new Promise<void>((resolve, reject) => {
      this.resolveDone = resolve;
      this.rejectDone = reject;
    });
  }

  async play(): Promise<A1GameResult> {
    const startedAt = Date.now();
    this.startedAt = startedAt;
    const host = this.options.host;
    const guest = this.options.guest;
    try {
      const created = await host.http.post<MatchSummaryResponse>('/api/matches', {
        gameId: 'seasons',
        visibility: 'private',
        options: {},
      });
      this.matchId = created.match.id;
      await guest.http.post(`/api/matches/${this.matchId}/join`);
      await host.http.post(`/api/matches/${this.matchId}/start`);

      await Promise.all([host.connect(), guest.connect()]);
      this.attach(host, this.hostSeat);
      this.attach(guest, this.guestSeat);
      host.join(this.matchId);
      guest.join(this.matchId);

      this.watchTimer = setInterval(() => this.watch(), 1_000);
      await this.done;
      return {
        matchId: this.matchId,
        seed: this.options.seed,
        host: host.account.username,
        guest: guest.account.username,
        winner: this.winner(),
        aborted: this.view?.aborted ?? false,
        version: this.lastVersion,
        actions: this.actionCount,
        illegal: this.illegal,
        durationMs: Date.now() - startedAt,
        finishedAt: Date.now(),
      };
    } catch (error) {
      this.failure = error instanceof Error ? error : new Error(String(error));
      throw this.failure;
    } finally {
      await this.cleanup();
    }
  }

  private attach(client: A1Client, seat: number): void {
    const socket = client.socket;
    if (!socket) return;
    // 初始 connect 事件在 A1Client.connect() resolve 前已经发生；先记下来，
    // 之后同一条 socket 再次 connect 才是真正的重连。
    if (socket.connected) this.hasConnected = true;
    socket.on('snapshot', (payload: ViewEnvelope) => this.onView(payload?.view, seat));
    socket.on('update', (payload: ViewEnvelope) => this.onView(payload?.view, seat));
    socket.on('error', (payload: ErrorEnvelope) => this.onError(payload));
    socket.on('connect', () => {
      this.debug(this.hasConnected ? 'socket_reconnect' : 'socket_connect', {
        seat,
        username: client.account.username,
      });
      this.hasConnected = true;
      if (!this.finished && this.matchId) client.join(this.matchId);
    });
    socket.on('disconnect', (reason: string) => this.debug('socket_disconnect', { seat, reason }));
  }

  private onView(view: MatchView | undefined, seat: number): void {
    if (!view || this.finished) return;
    if (view.matchId !== this.matchId) return;
    this.view = view;
    this.lastViewAt = Date.now();
    if (view.version < this.lastVersion) return;
    this.lastVersion = Math.max(this.lastVersion, view.version);

    this.debug('view', { version: view.version, status: view.status, seat, actor: view.currentSeat, myTurn: gameOf(view)?.myTurn });
    if (view.version > (this.inFlight?.version ?? -1)) {
      // 收到比已发送动作更新的 view：旧动作已被服务端接受（或已被后续动作取代）
      this.clearInFlight();
      this.excluded.clear();
    }

    if (view.status === 'finished' || view.aborted) {
      this.finished = true;
      this.resolveDone();
      return;
    }
    if (view.status !== 'active') return;
    this.activeSeen = true;

    if (this.inFlight) return;
    if (!canAct(view, seat)) return;
    this.act(view, seat);
  }

  private act(view: MatchView, seat: number): void {
    const game = gameOf(view);
    if (!game) return;
    let candidates: SeasonsAction[];
    try {
      candidates = generateCandidates(game, seat).filter((action) => !this.excluded.has(stableStringify(action)));
    } catch (error) {
      this.fail(error instanceof Error ? error : new Error(String(error)));
      return;
    }
    if (candidates.length === 0) {
      this.fail(new Error(`seed=${this.options.seed} seat=${seat} version=${view.version} 没有合法候选`));
      return;
    }
    let decision: PolicyDecision;
    try {
      decision = this.options.policy.decide(game, candidates, {
        seat,
        rng: createRng(`${this.options.seed}:${this.matchId}:${seat}:${view.version}:${this.seq}`),
        params: this.options.params,
        policyId: this.options.policy.id,
      });
    } catch (error) {
      this.fail(error instanceof Error ? error : new Error(String(error)));
      return;
    }
    if (this.stalled) return;
    if (this.options.stallAfter !== undefined && this.actionCount >= this.options.stallAfter) {
      this.stalled = true;
      this.debug('stall', { actionCount: this.actionCount });
      return;
    }
    const action = decision.action;
    this.send(seat, action, view.version);
  }

  private send(seat: number, action: SeasonsAction, version: number): void {
    const client = seat === this.hostSeat ? this.options.host : this.options.guest;
    const socket = client.socket;
    if (!socket) {
      this.fail(new Error('socket 已断开，无法发送动作'));
      return;
    }
    this.seq += 1;
    const actionId = `${this.matchId}:${seat}:${version}:${this.seq}`;
    const inFlight: InFlight = { actionId, action, version, sentAt: Date.now(), resends: 0, timer: null };
    this.inFlight = inFlight;
    this.actionCount += 1;
    this.debug('send', { actionId, seat, version, type: action.type });
    socket.emit('action', { t: 'action', matchId: this.matchId, actionId, action });
    if (
      !this.reconnected &&
      this.options.reconnectAfter !== undefined &&
      this.actionCount >= this.options.reconnectAfter
    ) {
      this.reconnected = true;
      setTimeout(() => {
        this.debug('force_reconnect', { seat });
        socket.io.engine.close();
      }, 50);
    }
    this.armTimeout(inFlight);
  }

  private armTimeout(inFlight: InFlight): void {
    if (inFlight.timer) clearTimeout(inFlight.timer);
    const timeout = this.options.actionTimeoutMs ?? 5_000;
    inFlight.timer = setTimeout(() => {
      if (this.inFlight !== inFlight || this.finished) return;
      if (inFlight.resends >= 1) {
        this.fail(new Error(`动作超时且重发后仍无响应: ${inFlight.actionId}`));
        return;
      }
      inFlight.resends += 1;
      this.debug('timeout_resend', { actionId: inFlight.actionId, version: inFlight.version });
      const seat = Number(inFlight.actionId.split(':')[1] ?? '0');
      const client = seat === this.hostSeat ? this.options.host : this.options.guest;
      client.socket?.emit('action', {
        t: 'action',
        matchId: this.matchId,
        actionId: inFlight.actionId,
        action: inFlight.action,
      });
      // 强制服务端回一份 snapshot，避免幂等重发没有广播而永远等不到 update
      client.join(this.matchId);
      this.armTimeout(inFlight);
    }, timeout);
  }

  private onError(payload: ErrorEnvelope): void {
    if (!payload || this.finished) return;
    this.debug('error', { code: payload.code, actionId: payload.actionId, message: payload.message });
    if (!payload.actionId || payload.actionId !== this.inFlight?.actionId) {
      if (payload.code === 'not_in_match' && this.matchId) {
        this.options.host.join(this.matchId);
        this.options.guest.join(this.matchId);
      }
      return;
    }
    const inFlight = this.inFlight;
    if (!inFlight) return;
    this.clearInFlight();

    if (RETRYABLE_BAD_ACTION.has(payload.code)) {
      this.illegal += 1;
      this.excluded.add(stableStringify(inFlight.action));
      if (this.illegal >= (this.options.maxIllegal ?? 3)) {
        this.fail(new Error(`连续非法动作 ${this.illegal} 次，最后错误: ${payload.code} ${shorten(payload.message)}`));
        return;
      }
      const view = this.view;
      const seat = Number(inFlight.actionId.split(':')[1] ?? '0');
      if (view) queueMicrotask(() => this.onView(view, seat));
      return;
    }
    if (payload.code === 'not_in_match') {
      this.options.host.join(this.matchId);
      this.options.guest.join(this.matchId);
      return;
    }
    if (payload.code === 'match_finished' || payload.code === 'not_your_turn' || payload.code === 'match_not_started') {
      return;
    }
    this.fail(new Error(`动作被拒绝: ${payload.code} ${shorten(payload.message)}`));
  }

  private watch(): void {
    if (this.finished) return;
    const now = Date.now();
    const watchdog = this.options.watchdogMs ?? 45_000;
    if (this.activeSeen && now - this.lastViewAt > watchdog) {
      this.fail(new Error(`watchdog: ${Math.round((now - this.lastViewAt) / 1000)}s 没有收到 view`));
      return;
    }
    if (!this.activeSeen && now - this.startedAt > (this.options.startTimeoutMs ?? 20_000)) {
      this.fail(new Error('watchdog: 开局超时'));
    }
  }

  private fail(error: Error): void {
    if (this.finished) return;
    this.finished = true;
    this.failure = error;
    this.rejectDone(error);
    void this.abort();
  }

  private async abort(): Promise<void> {
    if (!this.matchId) return;
    try {
      await this.options.host.http.post(`/api/matches/${this.matchId}/abort`);
    } catch {
      // 已经结束/已中止
    }
  }

  private winner(): number | null {
    if (!this.view) return null;
    return this.view.winner;
  }

  private debug(event: string, detail?: Record<string, unknown>): void {
    this.options.debug?.(event, { matchId: this.matchId, ...detail });
  }

  private clearInFlight(): void {
    if (!this.inFlight) return;
    if (this.inFlight.timer) clearTimeout(this.inFlight.timer);
    this.inFlight = null;
  }

  private async cleanup(): Promise<void> {
    this.finished = true;
    this.clearInFlight();
    if (this.watchTimer) {
      clearInterval(this.watchTimer);
      this.watchTimer = null;
    }
    if (this.matchId) {
      await Promise.allSettled([
        this.options.host.leaveMatch(this.matchId),
        this.options.guest.leaveMatch(this.matchId),
      ]);
    }
    this.options.host.disconnect();
    this.options.guest.disconnect();
  }
}

export { shorten as shortenMessage };
export { HttpError };
