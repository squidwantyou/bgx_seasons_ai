/** Offline audit: can candidates-v2 reproduce human actions from replay frames?
 * Input dir holds <match>.frames.json and <match>.actions.json dumped from bgx.db.
 * Usage: npx tsx --tsconfig tsconfig.runtime.json scripts/audit-coverage.ts --dir /tmp/cov-all [--limit N]
 */
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { seasons } from '@bgx/seasons/server/engine';
import { generateCandidatesV2 } from '../src/policy/candidates-v2.js';
import { stableStringify } from '../src/policy/candidates.js';

type Json = any;
const PAY_KEYS = new Set(['paidSources', 'paidElements', 'discountedElements']);
function canon(v: Json, ignorePay = false): Json {
  if (Array.isArray(v)) return v.map((x) => canon(x, ignorePay)).sort((a, b) => stableStringify(a).localeCompare(stableStringify(b)));
  if (v && typeof v === 'object') {
    const out: Json = {};
    for (const k of Object.keys(v).sort()) {
      if (ignorePay && PAY_KEYS.has(k)) continue;
      out[k] = canon(v[k], ignorePay);
    }
    return out;
  }
  return v;
}
function keyOf(action: Json, ignorePay = false) { return stableStringify(canon(action, ignorePay)); }
function shapeOf(action: Json) {
  if (action.type === 'resolve-choice') return `resolve-choice:${action.choice ? Object.keys(action.choice).sort().join('+') : 'empty'}`;
  const a = action as Json;
  return `${a.type}${a.badgeType ? `:${a.badgeType}` : ''}${a.cardUid ? `:${a.cardUid}` : ''}${a.element ? `:${a.element}` : ''}`;
}

const dir = process.argv.includes('--dir') ? process.argv[process.argv.indexOf('--dir') + 1] : '/tmp/cov-all';
const limitArg = process.argv.indexOf('--limit');
const limit = limitArg >= 0 ? Number(process.argv[limitArg + 1]) : Infinity;
const files = fs.readdirSync(dir).filter((f) => f.endsWith('.actions.json')).sort();
let totalActions = 0, evaluated = 0, exact = 0, loose = 0, noFrame = 0, badView = 0;
const byType: Record<string, { n: number; exact: number; loose: number; miss: number }> = {};
const misses: Json[] = [];
const noFrameByType: Record<string, number> = {};
const badByType: Record<string, number> = {};
const examples: Record<string, Json[]> = {};
function note(type: string) { return (byType[type] ??= { n: 0, exact: 0, loose: 0, miss: 0 }); }

for (const file of files.slice(0, limit)) {
  const match = file.replace('.actions.json', '');
  const actions: Json[] = JSON.parse(fs.readFileSync(path.join(dir, file), 'utf8') || '[]');
  const frameFile = path.join(dir, `${match}.frames.json`);
  if (!fs.existsSync(frameFile)) { noFrame += actions.length; continue; }
  const frames: Json[] = JSON.parse(fs.readFileSync(frameFile, 'utf8') || '[]');
  if (!actions.length) continue;
  const frameByState = new Map<number, Json>();
  for (const f of frames) frameByState.set(f.state_seq, f);
  const base = Math.min(...actions.map((a) => a.seq));
  for (const a of actions) {
    let human: Json;
    try { human = JSON.parse(a.payload); } catch { badView++; continue; }
    const type = String(human.type ?? 'undefined');
    totalActions++; note(type).n++;
    const st = frameByState.get(a.seq - base);
    if (!st) { noFrame++; noFrameByType[type] = (noFrameByType[type] ?? 0) + 1; continue; }
    let view: Json;
    try {
      view = seasons.view(JSON.parse(zlib.gunzipSync(Buffer.from(st.snap, 'hex')).toString()), a.seat, true);
    } catch { badView++; note(a.type).miss++; continue; }
    let cands: Json[];
    try { cands = generateCandidatesV2(view, a.seat); } catch (e) {
      badView++; badByType[type] = (badByType[type] ?? 0) + 1; misses.push({ match, seq: a.seq, type, reason: 'generator-threw', error: String(e) }); continue;
    }
    evaluated++;
    const target = keyOf(human);
    const targetLoose = keyOf(human, true);
    if (cands.some((c) => keyOf(c.action) === target)) { exact++; note(type).exact++; continue; }
    if (cands.some((c) => keyOf(c.action, true) === targetLoose)) {
      loose++; note(type).loose++;
      if (misses.length < 400) misses.push({ match, seq: a.seq, type, reason: 'payment-only', human, n: cands.length });
      continue;
    }
    note(type).miss++;
    const rec = { match, seq: a.seq, type, shape: shapeOf(human), human,
      pending: view.pendingChoice ? { kind: view.pendingChoice.kind, key: view.pendingChoice.key, options: view.pendingChoice.options } : null,
      phase: view.phase, turnOwner: view.turnOwner, currentPicker: view.currentPicker,
      n: cands.length, kinds: [...new Set(cands.map((c) => c.kind))], sample: cands.slice(0, 5).map((c) => c.action) };
    if (misses.length < 200) misses.push(rec);
    (examples[type] ??= []).push(rec);
  }
}
const summary = { dir, matches: files.length, totalActions, evaluated, exact, loose, noFrame, badView, noFrameByType, badByType,
  exactRate: evaluated ? exact / evaluated : 0, looseRate: evaluated ? (exact + loose) / evaluated : 0, byType };
console.log(JSON.stringify(summary, null, 2));
const out = path.join(dir, '..', `coverage-summary-${Date.now()}.json`);
fs.writeFileSync(out, JSON.stringify({ summary, misses, examples }, null, 2));
console.error('wrote', out);
