#!/usr/bin/env python3
"""Regenerate src/draft/default-model.ts from src/draft/model.json."""
import json, subprocess
from pathlib import Path
root = Path(__file__).resolve().parent.parent
m = json.loads((root / "src/draft/model.json").read_text())
scores = {int(k): v for k, v in m["cardScores"].items()}
lines = "\n".join(f"  {c}: {scores[c]}," for c in sorted(scores))
ts = f'''import {{ parseDraftModel, type DraftModel }} from './model.js';

/**
 * Causal (current-pack-only) draft prior, generated from BGA winner picks.
 * Regenerate with `pnpm draft:embed`.
 */
export const DEFAULT_DRAFT_MODEL: DraftModel = parseDraftModel({{
  schema: 1,
  kind: 'draft-winner-prior',
  source: {json.dumps(m.get("source", ""))},
  trainPicks: {m.get("trainPicks", 0)},
  testPicks: {m.get("testPicks", 0)},
  benchmark: {json.dumps(m.get("benchmark", {}))},
  cardScores: {{
{lines}
  }},
}});
'''
(root / "src/draft/default-model.ts").write_text(ts)
print("wrote src/draft/default-model.ts")
