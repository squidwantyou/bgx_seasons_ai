#!/usr/bin/env python3
"""M2 BC shard dataset: read `data/nn/shards/*.jsonl.gz` exported by
`scripts/export-nn-shards.ts` and feed the PyTorch model.

The shard record format is the cross-language contract in
`src/training/bc-shards.ts`:

    { version, encoderVersion, cardPoolHash, phase, matchId, seat, seq,
      split, playerCount, matchKind, humanIndex, state, actions }

This module itself only needs the standard library (so `--validate` can run on
the training-host-free machine); `collate_batch` imports torch + `model.py`
lazily and is the only torch-dependent helper here.

Usage (stdlib validation, no torch needed):
    python3 tools/nn/dataset.py --validate data/nn/shards
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterator, Sequence

SHARD_VERSION = 1
ENCODER_VERSION = 1
PHASES = {"draft": 0, "organize": 1, "play": 2, "ended": 3}
SPLITS = ("train", "val")


def read_manifest(shard_dir: str | Path) -> dict[str, Any]:
    manifest_path = Path(shard_dir) / "manifest.json"
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def iter_shard_records(path: str | Path) -> Iterator[dict[str, Any]]:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _cumulative_ends(dataset: "NnBcDataset") -> list[int]:
    ends: list[int] = []
    total = 0
    for count in dataset.counts:
        total += count
        ends.append(total)
    return ends


class NnBcDataset:
    """Indexable BC shard dataset with a small shard-content LRU cache."""

    def __init__(self, shard_dir: str | Path, split: str, cache_size: int = 2) -> None:
        """cache_size: 同时在内存里缓存的 shard 数；<= 0 表示缓存全部 shard。

        训练时数据按随机顺序遍历，shard 缓存太小会让每个 batch 反复重解压/解析
        几乎全部 shard（纯 Python 解析很慢）；训练机内存充足时应传 0。
        """
        if split not in SPLITS:
            raise ValueError(f"split 只能是 {SPLITS}：{split}")
        self.shard_dir = Path(shard_dir)
        self.manifest = read_manifest(self.shard_dir)
        if int(self.manifest.get("version", 0)) != SHARD_VERSION:
            raise ValueError(f"shard manifest version {self.manifest.get('version')} != {SHARD_VERSION}")
        entry = self.manifest["splits"][split]
        self.split = split
        self.shard_files = [self.shard_dir / shard["file"] for shard in entry["shards"]]
        self.counts = [int(shard["samples"]) for shard in entry["shards"]]
        self.total = sum(self.counts)
        if self.total != int(entry["samples"]):
            raise ValueError(
                f"manifest {split} sample mismatch: shards sum {self.total} vs {entry['samples']}"
            )
        self._ends = _cumulative_ends(self)
        self._cache: "OrderedDict[int, list[dict[str, Any]]]" = OrderedDict()
        self._cache_size = int(cache_size)  # <= 0: cache everything

    def __len__(self) -> int:
        return self.total

    def _load_shard(self, shard_index: int) -> list[dict[str, Any]]:
        if shard_index in self._cache:
            self._cache.move_to_end(shard_index)
            return self._cache[shard_index]
        records = list(iter_shard_records(self.shard_files[shard_index]))
        if len(records) != self.counts[shard_index]:
            raise ValueError(
                f"{self.shard_files[shard_index].name}: {len(records)} records vs manifest {self.counts[shard_index]}"
            )
        self._cache[shard_index] = records
        if self._cache_size > 0 and len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return records

    def __getitem__(self, index: int) -> dict[str, Any]:
        if index < 0:
            index += self.total
        if index < 0 or index >= self.total:
            raise IndexError(index)
        shard_index = bisect_right(self._ends, index)
        offset = index - (self._ends[shard_index - 1] if shard_index > 0 else 0)
        return self._load_shard(shard_index)[offset]


def load_card_table(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def collate_batch(records: Sequence[dict[str, Any]], card_table: dict[str, Any]) -> dict[str, Any]:
    """Model batch (via `model.collate`) + BC labels (`human_index`, `phase_index`)."""
    import torch

    try:
        from .model import collate
    except ImportError:  # direct script / sys.path usage
        from model import collate  # type: ignore

    batch = collate(records, card_table)
    batch["human_index"] = torch.tensor([int(r["humanIndex"]) for r in records], dtype=torch.long)
    batch["phase_index"] = torch.tensor(
        [PHASES.get(str(r.get("phase")), 3) for r in records], dtype=torch.long
    )
    # 自对弈样本带 `labelReward`（行动者视角终局分差）；人类/教师样本缺省 0。
    batch["label_reward"] = torch.tensor(
        [float(r.get("labelReward", 0.0)) for r in records], dtype=torch.float32
    )
    return batch


def validate_shards(shard_dir: str | Path, card_table_path: str | Path | None = None) -> dict[str, Any]:
    """Stdlib validation: manifest, record versions, shapes, label bounds."""
    manifest = read_manifest(shard_dir)
    table_hash = None
    card_table_path = card_table_path or (Path(shard_dir).parent / "card_table.json")
    if Path(card_table_path).exists():
        table_hash = load_card_table(card_table_path).get("cardPoolHash")
    if table_hash is not None and manifest.get("cardPoolHash") != table_hash:
        raise ValueError(
            f"cardPoolHash mismatch: manifest {manifest.get('cardPoolHash')} vs card table {table_hash}"
        )
    summary: dict[str, Any] = {
        "manifestVersion": manifest.get("version"),
        "encoderVersion": manifest.get("encoderVersion"),
        "cardPoolHash": manifest.get("cardPoolHash"),
        "totals": manifest.get("totals"),
        "splits": {},
    }
    for split in SPLITS:
        entry = manifest["splits"][split]
        samples = 0
        by_phase: dict[str, int] = {}
        by_player_count: dict[str, int] = {}
        by_match_kind: dict[str, int] = {}
        shard_counts: list[int] = []
        for shard in entry["shards"]:
            path = Path(shard_dir) / shard["file"]
            count = 0
            for record in iter_shard_records(path):
                if int(record.get("version", 0)) != SHARD_VERSION:
                    raise ValueError(f"{path.name}: bad record version {record.get('version')}")
                if int(record.get("encoderVersion", 0)) != ENCODER_VERSION:
                    raise ValueError(f"{path.name}: bad encoderVersion {record.get('encoderVersion')}")
                if record.get("cardPoolHash") != manifest.get("cardPoolHash"):
                    raise ValueError(f"{path.name}: record cardPoolHash mismatch")
                if record.get("split") != split:
                    raise ValueError(f"{path.name}: record split {record.get('split')} != {split}")
                actions = record.get("actions") or []
                human_index = int(record.get("humanIndex", -1))
                if not actions:
                    raise ValueError(f"{path.name}: record has no actions")
                if not 0 <= human_index < len(actions):
                    raise ValueError(
                        f"{path.name}: humanIndex {human_index} out of range for {len(actions)} actions"
                    )
                state = record.get("state") or {}
                if len(state.get("globalFeatures") or []) != 64:
                    raise ValueError(f"{path.name}: globalFeatures length != 64")
                if len(state.get("choiceContext") or []) != 16:
                    raise ValueError(f"{path.name}: choiceContext length != 16")
                for action in actions:
                    if len(action.get("params") or []) != 24:
                        raise ValueError(f"{path.name}: action params length != 24")
                    if len(action.get("phi") or []) != 16:
                        raise ValueError(f"{path.name}: action phi length != 16")
                count += 1
                samples += 1
                by_phase[str(record.get("phase"))] = by_phase.get(str(record.get("phase")), 0) + 1
                key = str(record.get("playerCount"))
                by_player_count[key] = by_player_count.get(key, 0) + 1
                kind = str(record.get("matchKind"))
                by_match_kind[kind] = by_match_kind.get(kind, 0) + 1
            if count != int(shard["samples"]):
                raise ValueError(f"{path.name}: {count} records vs manifest {shard['samples']}")
            shard_counts.append(count)
        if samples != int(entry["samples"]):
            raise ValueError(f"{split}: {samples} records vs manifest {entry['samples']}")
        summary["splits"][split] = {
            "samples": samples,
            "matches": entry["matches"],
            "shards": shard_counts,
            "byPhase": by_phase,
            "byPlayerCount": by_player_count,
            "byMatchKind": by_match_kind,
        }
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BC shard reader / validator (stdlib only)")
    parser.add_argument("--validate", metavar="SHARD_DIR", help="validate shard dir + manifest")
    parser.add_argument("--card-table", help="card table JSON (default: <shard-dir>/../card_table.json)")
    args = parser.parse_args(argv)
    if not args.validate:
        parser.error("need --validate <shard-dir>")
    summary = validate_shards(args.validate, args.card_table)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
