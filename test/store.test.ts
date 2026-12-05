import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { defaultParams } from '../src/policy/params.js';
import { loadCurrent, paramsId, promote, readCurrent, rollback } from '../src/policy/store.js';

const ENGINE = {
  package: '@bgx/seasons',
  version: '0.1.0',
  commit: '5e36259aa4d20fc6c569b4eb73c33d9ab19b304e',
  engineSha256: '1c30479737d9836f6f20696d90d1f3c5524f876ad0b21df08287d32dcfcd025c',
};

function dir(): string {
  return mkdtempSync(join(tmpdir(), 'bgx-policy-'));
}

describe('policy store', () => {
  it('晋升后 current 指向版本，可加载', () => {
    const d = dir();
    const params = defaultParams();
    const result = promote(d, params, { engine: ENGINE, source: 'test' });
    expect(result.id).toBe(paramsId(params));
    expect(result.previous).toBeNull();
    const loaded = loadCurrent(d, ENGINE);
    expect(loaded.version.params).toEqual(params);
    expect(loaded.pointer.source).toBe('test');
  });

  it('第二次晋升记录 previous，回滚可恢复', () => {
    const d = dir();
    const first = defaultParams();
    const second = { ...defaultParams(), thresholds: { minSummonScore: 1.5, endTurnBias: 0.2 } };
    const a = promote(d, first, { engine: ENGINE });
    const b = promote(d, second, { engine: ENGINE });
    expect(b.previous).toBe(a.id);
    expect(loadCurrent(d).version.params).toEqual(second);
    const back = rollback(d, { engine: ENGINE });
    expect(back.id).toBe(a.id);
    expect(back.previous).toBe(b.id);
    expect(loadCurrent(d).version.params).toEqual(first);
  });

  it('没有 previous 时拒绝回滚', () => {
    const d = dir();
    promote(d, defaultParams(), { engine: ENGINE });
    expect(() => rollback(d, { engine: ENGINE })).toThrow(/previous/);
  });

  it('引擎指纹不一致拒绝加载', () => {
    const d = dir();
    promote(d, defaultParams(), { engine: ENGINE });
    expect(() => loadCurrent(d, { ...ENGINE, engineSha256: '0'.repeat(64) })).toThrow(/指纹/);
    expect(() => loadCurrent(d, { ...ENGINE, version: '9.9.9' })).toThrow(/指纹/);
  });

  it('版本文件被篡改时拒绝加载', () => {
    const d = dir();
    const params = defaultParams();
    promote(d, params, { engine: ENGINE });
    const path = join(d, 'versions', `${paramsId(params)}.json`);
    const fs = require('node:fs') as typeof import('node:fs');
    const json = JSON.parse(fs.readFileSync(path, 'utf8')) as { params: { weights: { hand: number } } };
    json.params.weights.hand = 1.5;
    fs.writeFileSync(path, JSON.stringify(json));
    expect(() => loadCurrent(d)).toThrow(/指纹/);
  });

  it('current 不存在时明确报错', () => {
    const d = dir();
    expect(readCurrent(d)).toBeNull();
    expect(() => loadCurrent(d)).toThrow(/current\.json/);
  });
});
