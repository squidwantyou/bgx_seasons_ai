/**
 * 单个 bot 的连接：HTTP 会话 + 一条 socket。
 */
import { io, type Socket } from 'socket.io-client';
import type { HttpClient } from './http.js';
import type { Account } from './accounts.js';

export interface A1ClientOptions {
  readonly baseUrl: string;
  readonly account: Account;
  readonly http: HttpClient;
  readonly socketTimeoutMs?: number;
}

export class A1Client {
  readonly account: Account;
  readonly http: HttpClient;
  readonly baseUrl: string;
  private readonly socketTimeoutMs: number;
  private current: Socket | null = null;

  constructor(options: A1ClientOptions) {
    this.account = options.account;
    this.http = options.http;
    this.baseUrl = options.baseUrl.replace(/\/$/, '');
    this.socketTimeoutMs = options.socketTimeoutMs ?? 10_000;
  }

  get socket(): Socket | null {
    return this.current;
  }

  async connect(): Promise<Socket> {
    if (this.current) this.disconnect();
    const socket = io(this.baseUrl, {
      path: '/socket.io',
      transports: ['websocket'],
      extraHeaders: { Cookie: this.http.jar.header() },
      reconnection: true,
      reconnectionAttempts: 10,
      reconnectionDelayMax: 5000,
      timeout: this.socketTimeoutMs,
      forceNew: true,
    });
    this.current = socket;
    await new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => {
        cleanup();
        socket.disconnect();
        reject(new Error(`socket 连接超时: ${this.account.username}`));
      }, this.socketTimeoutMs);
      const onConnect = (): void => {
        cleanup();
        resolve();
      };
      const onError = (error: Error): void => {
        cleanup();
        socket.disconnect();
        reject(new Error(`socket 连接失败: ${error.message}`));
      };
      const cleanup = (): void => {
        clearTimeout(timer);
        socket.off('connect', onConnect);
        socket.off('connect_error', onError);
      };
      socket.on('connect', onConnect);
      socket.on('connect_error', onError);
    });
    return socket;
  }

  join(matchId: string): void {
    this.current?.emit('join', { t: 'join', matchId });
  }

  async leaveMatch(matchId: string): Promise<void> {
    this.current?.emit('leave', { t: 'leave' });
    try {
      await this.http.post(`/api/matches/${matchId}/leave`);
    } catch {
      // 已结束/已离开时忽略
    }
  }

  disconnect(): void {
    this.current?.disconnect();
    this.current = null;
  }
}
