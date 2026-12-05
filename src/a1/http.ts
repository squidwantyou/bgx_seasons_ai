/**
 * A1 HTTP 客户端：JSON + cookie + 统一错误。
 */
import { CookieJar } from './cookies.js';

export class HttpError extends Error {
  readonly status: number;
  readonly code: string;
  readonly body: unknown;

  constructor(status: number, code: string, message: string, body: unknown) {
    super(`${status} ${code}: ${message}`);
    this.name = 'HttpError';
    this.status = status;
    this.code = code;
    this.body = body;
  }
}

export interface HttpClientOptions {
  readonly baseUrl: string;
  readonly jar: CookieJar;
  readonly timeoutMs?: number;
}

interface ErrorPayload {
  code?: string;
  message?: string;
  error?: { code?: string; message?: string };
}

function parseError(status: number, text: string): HttpError {
  let body: unknown = text;
  try {
    body = JSON.parse(text) as unknown;
  } catch {
    // 非 JSON
  }
  const payload = (body ?? {}) as ErrorPayload;
  const code = payload.error?.code ?? payload.code ?? `http_${status}`;
  const message = payload.error?.message ?? payload.message ?? text.slice(0, 200) ?? '';
  return new HttpError(status, code, message, body);
}

export class HttpClient {
  readonly baseUrl: string;
  readonly jar: CookieJar;
  private readonly timeoutMs: number;

  constructor(options: HttpClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/$/, '');
    this.jar = options.jar;
    this.timeoutMs = options.timeoutMs ?? 15_000;
  }

  async request<T>(method: string, path: string, body?: unknown): Promise<T> {
    const headers: Record<string, string> = { accept: 'application/json' };
    if (body !== undefined) headers['content-type'] = 'application/json';
    if (this.jar.header()) headers.cookie = this.jar.header();
    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}${path}`, {
        method,
        headers,
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (error) {
      const cause = error instanceof Error ? error.message : String(error);
      throw new HttpError(0, 'network_error', `请求 ${method} ${path} 失败: ${cause}`, null);
    }
    this.jar.absorb(response);
    const text = await response.text();
    if (!response.ok) throw parseError(response.status, text);
    if (!text) return undefined as T;
    try {
      return JSON.parse(text) as T;
    } catch {
      throw new HttpError(response.status, 'invalid_json', `响应不是 JSON: ${path}`, text.slice(0, 200));
    }
  }

  get<T>(path: string): Promise<T> {
    return this.request<T>('GET', path);
  }

  post<T>(path: string, body?: unknown): Promise<T> {
    return this.request<T>('POST', path, body);
  }
}
