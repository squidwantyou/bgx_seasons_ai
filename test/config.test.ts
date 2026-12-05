import { describe, expect, it } from 'vitest';
import { loadConfig } from '../src/config.js';
import { AppError } from '../src/errors.js';

describe('loadConfig', () => {
  it('空环境给出本机默认值', () => {
    const config = loadConfig({}, { cwd: '/srv/app' });
    expect(config.mode).toBe('a2');
    expect(config.bgxUrl).toBe('http://127.0.0.1:8787');
    expect(config.engineDir).toBe('/home/squid/DSH_workspace/bgx_seasons');
    expect(config.dataDir).toBe('/var/lib/bgx-seasons-ai');
    expect(config.policyDir).toBe('/var/lib/bgx-seasons-ai/policies/seasons-2p');
    expect(config.accountsFile).toBe('/var/lib/bgx-seasons-ai/accounts/seasons-2p.json');
    expect(config.logLevel).toBe('info');
    expect(config.a2.maxSteps).toBe(20_000);
  });

  it('相对路径按 cwd 解析，URL 去掉尾斜杠', () => {
    const config = loadConfig(
      {
        BGX_AI_MODE: 'a1',
        BGX_URL: 'http://127.0.0.1:8791/',
        BGX_ENGINE_DIR: './engine',
        BGX_AI_DATA_DIR: './data',
        BGX_AI_LOG_LEVEL: 'debug',
        BGX_AI_A2_MAX_STEPS: '123',
      },
      { cwd: '/srv/app' },
    );
    expect(config.mode).toBe('a1');
    expect(config.bgxUrl).toBe('http://127.0.0.1:8791');
    expect(config.engineDir).toBe('/srv/app/engine');
    expect(config.dataDir).toBe('/srv/app/data');
    expect(config.policyDir).toBe('/srv/app/data/policies/seasons-2p');
    expect(config.logLevel).toBe('debug');
    expect(config.a2.maxSteps).toBe(123);
  });

  it('非法配置抛 ERR_CONFIG', () => {
    try {
      loadConfig({ BGX_AI_MODE: 'a9' });
      throw new Error('应当抛错');
    } catch (error) {
      expect(error).toBeInstanceOf(AppError);
      expect((error as AppError).code).toBe('ERR_CONFIG');
    }
  });
});
