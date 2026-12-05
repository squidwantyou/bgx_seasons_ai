/**
 * A1 账号：账号文件、cookie jar、注册/登录。
 *
 * 训练服直连时首次运行会自动注册（BGX 的 register 会把当前游客升级为账号）；
 * 之后只要 cookie 有效就不会再登录，避免触发登录频率限制。
 */
import { randomBytes } from 'node:crypto';
import { chmodSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { HttpClient, HttpError } from './http.js';
import { CookieJar } from './cookies.js';

export interface Account {
  readonly username: string;
  readonly password: string;
  readonly name: string;
}

interface MeResponse {
  user: { id: string; name: string; username: string | null };
}

export function loadAccounts(path: string): Account[] {
  if (!existsSync(path)) throw new Error(`账号文件不存在: ${path}`);
  const raw = JSON.parse(readFileSync(path, 'utf8')) as unknown;
  if (!Array.isArray(raw)) throw new Error(`账号文件必须是数组: ${path}`);
  const accounts: Account[] = [];
  for (const entry of raw) {
    if (!entry || typeof entry !== 'object') throw new Error('账号条目必须是对象');
    const record = entry as Record<string, unknown>;
    if (typeof record.username !== 'string' || typeof record.password !== 'string') {
      throw new Error('账号条目缺少 username/password');
    }
    accounts.push({
      username: record.username,
      password: record.password,
      name: typeof record.name === 'string' ? record.name : record.username,
    });
  }
  return accounts;
}

export function ensureAccountsFile(path: string, count = 8): Account[] {
  if (existsSync(path)) return loadAccounts(path);
  const accounts: Account[] = [];
  for (let index = 0; index < count; index += 1) {
    const suffix = String(index + 1).padStart(2, '0');
    accounts.push({
      username: `bgx_ai_${suffix}`,
      password: randomBytes(18).toString('base64url'),
      name: `BGX-AI-${suffix}`,
    });
  }
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, `${JSON.stringify(accounts, null, 2)}\n`, { mode: 0o600 });
  chmodSync(path, 0o600);
  return accounts;
}

export interface ProvisionOptions {
  readonly baseUrl: string;
  readonly cookieDir: string;
  readonly timeoutMs?: number;
  readonly onLog?: (message: string, detail?: Record<string, unknown>) => void;
}

export interface ProvisionedAccount {
  readonly account: Account;
  readonly http: HttpClient;
}

async function register(http: HttpClient, account: Account): Promise<void> {
  await http.post('/api/auth/register', {
    username: account.username,
    password: account.password,
    name: account.name,
  });
}

async function login(http: HttpClient, account: Account): Promise<void> {
  await http.post('/api/auth/login', {
    username: account.username,
    password: account.password,
  });
}

async function me(http: HttpClient): Promise<MeResponse['user']> {
  const data = await http.get<MeResponse>('/api/me');
  return data.user;
}

/**
 * 确保某个账号可用：
 * 1. 带已有 cookie 请求 /api/me；用户名匹配直接复用。
 * 2. 否则注册（游客升级）；用户名已被占用则登录。
 * 3. 成功后把 cookie 落盘（600）。
 */
export async function provisionAccount(account: Account, options: ProvisionOptions): Promise<ProvisionedAccount> {
  const jarPath = join(options.cookieDir, `${account.username}.json`);
  const jar = CookieJar.load(jarPath);
  const http = new HttpClient({ baseUrl: options.baseUrl, jar, ...(options.timeoutMs === undefined ? {} : { timeoutMs: options.timeoutMs }) });
  options.onLog?.('account.provision.start', { username: account.username });

  let user = await me(http);
  if (user.username === account.username) {
    jar.save(jarPath);
    options.onLog?.('account.cookie_reused', { username: account.username, userId: user.id });
    return { account, http };
  }

  if (user.username !== null && user.username !== account.username) {
    // cookie 属于别的账号，清掉重新以游客身份开始
    jar.clear();
    http.jar.clear();
    user = await me(http);
  }

  try {
    await register(http, account);
    options.onLog?.('account.registered', { username: account.username });
  } catch (error) {
    if (error instanceof HttpError && error.code === 'username_taken') {
      try {
        await login(http, account);
        options.onLog?.('account.logged_in', { username: account.username });
      } catch (loginError) {
        const message = loginError instanceof Error ? loginError.message : String(loginError);
        throw new Error(`账号 ${account.username} 登录失败: ${message}`);
      }
    } else {
      throw error;
    }
  }

  const verified = await me(http);
  if (verified.username !== account.username) {
    throw new Error(`账号 ${account.username} 会话校验失败（当前: ${verified.username ?? 'guest'}）`);
  }
  jar.save(jarPath);
  options.onLog?.('account.ready', { username: account.username, userId: verified.id });
  return { account, http };
}
