/**
 * 极简 cookie jar：只服务单个 BGX host 的 bgx_sid。
 *
 * 训练服直连 127.0.0.1:8791 时服务端仍会下发 Path=/bgx 的 cookie，
 * 导致 fetch 按路径过滤后不会带回 /api/*。这里忽略 Path/Domain，始终按
 * 名字发送，正好绕开直连与反代路径不一致的问题。
 */
import { chmodSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';

export class CookieJar {
  private readonly cookies = new Map<string, string>();

  static load(path: string): CookieJar {
    const jar = new CookieJar();
    if (!existsSync(path)) return jar;
    try {
      const raw = JSON.parse(readFileSync(path, 'utf8')) as unknown;
      if (raw && typeof raw === 'object' && 'cookies' in raw) {
        const cookies = (raw as { cookies: unknown }).cookies;
        if (cookies && typeof cookies === 'object') {
          for (const [name, value] of Object.entries(cookies)) {
            if (typeof value === 'string') jar.cookies.set(name, value);
          }
        }
      }
    } catch {
      // 损坏的 jar 当作空，重新登录
    }
    return jar;
  }

  save(path: string): void {
    mkdirSync(dirname(path), { recursive: true });
    const payload = { cookies: Object.fromEntries(this.cookies) };
    writeFileSync(path, `${JSON.stringify(payload, null, 2)}\n`, { mode: 0o600 });
    chmodSync(path, 0o600);
  }

  get(name: string): string | undefined {
    return this.cookies.get(name);
  }

  set(name: string, value: string): void {
    this.cookies.set(name, value);
  }

  clear(): void {
    this.cookies.clear();
  }

  header(): string {
    return [...this.cookies.entries()].map(([name, value]) => `${name}=${value}`).join('; ');
  }

  /** 从 fetch 响应的 Set-Cookie 头吸收 cookie（Node 22 支持 getSetCookie）。 */
  absorb(response: Response): void {
    const headers = response.headers as Headers & { getSetCookie?: () => string[] };
    const list = headers.getSetCookie?.() ?? [];
    for (const line of list) {
      const first = line.split(';', 1)[0] ?? '';
      const eq = first.indexOf('=');
      if (eq <= 0) continue;
      const name = first.slice(0, eq).trim();
      const value = first.slice(eq + 1).trim();
      if (!name) continue;
      if (value === '' || /max-age=0/i.test(line)) this.cookies.delete(name);
      else this.cookies.set(name, value);
    }
  }
}
