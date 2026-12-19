import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';

import { nnCardTable } from '../src/nn/card-table.js';

/**
 * 导出 Python 训练侧读的 NN 卡表/词表快照。
 *
 *   pnpm nn:card-table [outPath]
 *
 * 默认写 data/nn/card_table.json；cardPoolHash 变了说明上游卡表或本文件
 * 的特征定义变了，训练缓存应当作废。
 */
const out = process.argv[2] ?? 'data/nn/card_table.json';
const table = nnCardTable();
mkdirSync(dirname(out), { recursive: true });
writeFileSync(out, JSON.stringify(table));
console.log(
  JSON.stringify({ out, cards: table.cards.length, hash: table.cardPoolHash }),
);
