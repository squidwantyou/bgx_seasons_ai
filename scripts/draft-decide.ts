import { readFileSync } from 'node:fs';
import { DraftDecisionEngine } from '../src/draft/engine.js';
import { parseDraftModel } from '../src/draft/model.js';

function arg(name: string, fallback?: string): string | undefined {
  const index = process.argv.indexOf(name);
  if (index < 0) return fallback;
  const value = process.argv[index + 1];
  if (value === undefined) throw new Error(`missing value for ${name}`);
  return value;
}

function listArg(name: string): number[] {
  const raw = arg(name, '');
  if (!raw) return [];
  return raw.split(',').map((part) => {
    const value = Number(part.trim());
    if (!Number.isInteger(value)) throw new Error(`invalid card id: ${part}`);
    return value;
  });
}

const modelPath = arg('--model', 'src/draft/model.json');
if (modelPath === undefined) throw new Error('missing model path');
const model = parseDraftModel(JSON.parse(readFileSync(modelPath, 'utf8')));
const pack = listArg('--pack');
if (pack.length === 0) throw new Error('--pack is required, e.g. --pack 1,2,3');
const own = listArg('--own');
const seatRaw = Number(arg('--seat', '0'));
const seat = seatRaw === 1 ? 1 : 0;
const pickIndex = Number(arg('--pick', '1'));
const engine = new DraftDecisionEngine(model);
const decision = engine.decide({ pack, own, seat, pickIndex });
console.log(JSON.stringify({ engine: 'draft-only', model: model.kind, decision }, null, 2));
