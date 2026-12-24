#!/usr/bin/env python3
"""M2: behavior-cloning trainer for the Seasons NN policy.

Reads the shard dataset exported by `scripts/export-nn-shards.ts` (JSONL.gz +
manifest.json, the cross-language contract in `src/training/bc-shards.ts`),
fits the PyTorch model in `tools/nn/model.py` against the human action index,
and writes both a `.pt` checkpoint and the engine-readable `bc-model.json`
(see `src/nn/model.ts` `NnModelFile` / `parseNnModelFile`).

Requires PyTorch (not available on the game server; run on the training host
or a local venv). The shard reader / validator in `dataset.py` is stdlib-only.

Loss: cross-entropy over the candidate action scores (masked), exactly the
ranking the online policy uses (`NnPolicy.decide` picks argmax score), plus a
small value auxiliary head trained to the binary outcome when the record's
`view.scores`/outcome data is available (optional; skipped if absent).
`--advantage-scale τ` switches to advantage-weighted regression (AWR):
weight = exp(clamp((labelReward - baseline)/τ, -8, 8)), used for self-play
records that carry a final score margin per decision.

Output layout (default):
    data/nn/bc-model.json      engine-readable weights (export_weight_file)
    data/nn/bc-model.pt        PyTorch state_dict + metadata
    data/nn/bc-model-report.json   training/eval report (top1, loss history)

Usage:
    python3 tools/nn/train_bc.py --shards data/nn/shards --out data/nn \
        --card-table data/nn/card_table.json --epochs 12 --batch-size 64
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

# Make `tools.nn` importable when this script is run directly.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dataset import PHASES, NnBcDataset, collate_batch, load_card_table  # noqa: E402


def build_model(card_table: dict[str, Any], device: "Any", seed: int) -> "Any":
    import torch

    from model import NnModel

    torch.manual_seed(seed)
    model = NnModel(card_table)
    return model.to(device)


def move_batch(batch: dict[str, Any], device: "Any") -> dict[str, Any]:
    import torch

    moved: dict[str, Any] = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
    return moved


def candidate_top1(scores: "Any", action_mask: "Any", labels: "Any") -> "Any":
    """Number of rows whose argmax over valid actions equals the human label."""
    import torch

    masked = scores.masked_fill(~action_mask, float("-inf"))
    predicted = masked.argmax(dim=-1)
    return (predicted == labels).sum()


def evaluate(model: "Any", dataset: NnBcDataset, card_table: dict[str, Any],
             device: "Any", batch_size: int, max_batches: int | None = None) -> dict[str, Any]:
    import torch

    model.eval()
    total = 0
    correct = 0
    by_phase_correct = {0: 0, 1: 0, 2: 0, 3: 0}
    by_phase_total = {0: 0, 1: 0, 2: 0, 3: 0}
    batches = 0
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            records = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            batch = move_batch(collate_batch(records, card_table), device)
            output = model.forward(batch)
            scores = output["scores"]
            masked = scores.masked_fill(~batch["action_mask"], float("-inf"))
            predicted = masked.argmax(dim=-1)
            labels = batch["human_index"]
            hits = (predicted == labels)
            total += int(labels.numel())
            correct += int(hits.sum())
            for phase_index, hit, label in zip(batch["phase_index"].tolist(), hits.tolist(),
                                               batch["human_index"].tolist()):
                by_phase_total[int(phase_index)] += 1
                by_phase_correct[int(phase_index)] += 1 if hit else 0
            batches += 1
            if max_batches is not None and batches >= max_batches:
                break
    top1 = correct / total if total else 0.0
    phase_names = {v: k for k, v in PHASES.items()}
    return {
        "samples": total,
        "correct": correct,
        "top1": top1,
        "byPhase": {
            phase_names.get(k, str(k)): {
                "samples": by_phase_total[k],
                "top1": (by_phase_correct[k] / by_phase_total[k]) if by_phase_total[k] else 0.0,
            }
            for k in sorted(by_phase_total)
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="BC trainer for the Seasons NN policy")
    parser.add_argument("--shards", default="data/nn/shards", help="shard dir with manifest.json")
    parser.add_argument("--out", default="data/nn", help="output dir (bc-model.json/.pt/report)")
    parser.add_argument("--card-table", default="data/nn/card_table.json")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu", help="torch device (cpu/cuda)")
    parser.add_argument("--eval-every", type=int, default=1, help="0 disables per-epoch val")
    parser.add_argument("--max-val-batches", type=int, default=50,
                        help="cap val batches per epoch (0 = full val, slower)")
    parser.add_argument("--limit-train", type=int, default=0, help="0 = full train split")
    parser.add_argument("--limit-val", type=int, default=0, help="0 = full val split")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=4,
                        help="early stop after N epochs without val improvement (0 = off)")
    parser.add_argument("--init", default="",
                        help="warm-start from an exported weight file (e.g. a previous bc-model.json)")
    parser.add_argument("--cache-shards", type=int, default=0,
                        help="number of shards kept in memory (default 0 = all; random order needs this)")
    parser.add_argument("--advantage-scale", type=float, default=0.0,
                        help="AWR 温度 τ：loss 权重 = exp(clamp((labelReward - baseline)/τ, -8, 8))；0 = 普通 CE")
    parser.add_argument("--reward-baseline", type=float, default=None,
                        help="优势基线；默认按 train split 的 labelReward 均值")
    parser.add_argument("--dry-run", action="store_true", help="validate shards and exit")
    args = parser.parse_args(argv)

    # Validate + load first so a bad shard fails before touching torch.
    train_set = NnBcDataset(args.shards, "train", cache_size=args.cache_shards)
    val_set = NnBcDataset(args.shards, "val", cache_size=args.cache_shards)
    card_table = load_card_table(args.card_table)
    manifest = train_set.manifest
    if card_table.get("cardPoolHash") != manifest.get("cardPoolHash"):
        raise SystemExit(
            f"card table cardPoolHash {card_table.get('cardPoolHash')} != shard manifest "
            f"{manifest.get('cardPoolHash')}"
        )
    if args.dry_run:
        print(json.dumps({
            "shards": args.shards,
            "trainSamples": len(train_set),
            "valSamples": len(val_set),
            "cardPoolHash": manifest.get("cardPoolHash"),
        }, ensure_ascii=False, indent=2))
        return 0

    try:
        import torch
        from model import NnModel
    except ImportError as error:
        raise SystemExit(
            f"PyTorch 未安装（{error}）；train_bc.py 需要 torch + tools/nn/model.py 依赖。"
        ) from error

    device = torch.device(args.device)
    model = build_model(card_table, device, args.seed)
    if args.init:
        payload = json.loads(Path(args.init).read_text(encoding="utf-8"))
        model = NnModel.from_weight_payload(payload, card_table, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_indices = list(range(min(len(train_set), args.limit_train or len(train_set))))
    val_indices = list(range(min(len(val_set), args.limit_val or len(val_set))))
    reward_baseline = 0.0
    if args.advantage_scale > 0:
        if args.reward_baseline is not None:
            reward_baseline = float(args.reward_baseline)
        else:
            total_reward = 0.0
            for index in train_indices:
                total_reward += float(train_set[index].get("labelReward", 0.0))
            reward_baseline = total_reward / max(1, len(train_indices))
    rng = torch.Generator()
    rng.manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "bc-model-report.json"
    pt_path = out_dir / "bc-model.pt"
    json_path = out_dir / "bc-model.json"

    history: list[dict[str, Any]] = []
    best_top1 = -1.0
    best_epoch = -1
    stale_epochs = 0
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.time()
        order = torch.randperm(len(train_indices), generator=rng).tolist()
        total_loss = 0.0
        batches = 0
        seen = 0
        for start in range(0, len(order), args.batch_size):
            chunk = [train_indices[i] for i in order[start:start + args.batch_size]]
            records = [train_set[i] for i in chunk]
            batch = move_batch(collate_batch(records, card_table), device)
            optimizer.zero_grad(set_to_none=True)
            output = model.forward(batch)
            scores = output["scores"].masked_fill(~batch["action_mask"], float("-inf"))
            if args.advantage_scale > 0:
                weights = torch.exp(torch.clamp(
                    (batch["label_reward"] - reward_baseline) / args.advantage_scale, -8.0, 8.0))
                per_sample = torch.nn.functional.cross_entropy(
                    scores, batch["human_index"], reduction="none")
                loss = (per_sample * weights).sum() / weights.sum().clamp_min(1e-8)
            else:
                loss = torch.nn.functional.cross_entropy(scores, batch["human_index"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach())
            batches += 1
            seen += len(chunk)
        entry: dict[str, Any] = {
            "epoch": epoch,
            "trainLoss": total_loss / max(1, batches),
            "trainSamples": seen,
            "seconds": round(time.time() - epoch_started, 2),
        }
        if args.eval_every and epoch % args.eval_every == 0:
            eval_set = val_set
            if len(val_indices) < len(val_set):
                # Small eval subset: wrap indices by cloning the dataset view.
                eval_set = _SubsetDataset(val_set, val_indices)
            max_batches = None if args.max_val_batches == 0 else args.max_val_batches
            metrics = evaluate(model, eval_set, card_table, device, args.batch_size, max_batches)
            entry["val"] = metrics
            if metrics["top1"] > best_top1:
                best_top1 = metrics["top1"]
                best_epoch = epoch
                stale_epochs = 0
                torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                            "cardPoolHash": manifest.get("cardPoolHash")}, pt_path)
                payload = model.export_weight_file(
                    manifest["cardPoolHash"],
                    {"source": "bc", "epoch": epoch, "valTop1": metrics["top1"],
                     "seed": args.seed},
                )
                json_path.write_text(
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8",
                )
            else:
                stale_epochs += 1
        history.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        if args.patience and stale_epochs >= args.patience and len(history) >= 2:
            break

    final_saved = False
    if best_epoch < 0:
        # `--eval-every 0`（不跑 val）时以前什么都不写盘；现在落盘最后一轮权重。
        best_epoch = args.epochs
        best_top1 = None
        final_saved = True
        torch.save({"state_dict": model.state_dict(), "epoch": args.epochs,
                    "cardPoolHash": manifest.get("cardPoolHash")}, pt_path)
        payload = model.export_weight_file(
            manifest["cardPoolHash"],
            {"source": "bc", "epoch": args.epochs, "valTop1": None,
             "seed": args.seed, "finalSaved": True},
        )
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    # 最终 epoch 的权重大概率不是 val top1 最优的那个：AWR/RL 目标下 val top1
    # 不再代表棋力，所以无论 best 选在哪一轮，都另外落一份「最终权重」供评估。
    final_weights_path = out_dir / "bc-model-final.json"
    final_pt_path = out_dir / "bc-model-final.pt"
    last_val = history[-1].get("val", {}) if history else {}
    final_top1 = last_val.get("top1") if isinstance(last_val, dict) else None
    final_epoch = history[-1].get("epoch", args.epochs) if history else args.epochs
    torch.save({"state_dict": model.state_dict(), "epoch": final_epoch,
                "cardPoolHash": manifest.get("cardPoolHash")}, final_pt_path)
    final_payload = model.export_weight_file(
        manifest["cardPoolHash"],
        {"source": "bc", "epoch": final_epoch, "valTop1": final_top1,
         "seed": args.seed, "final": True},
    )
    final_weights_path.write_text(
        json.dumps(final_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    report = {
        "shards": str(args.shards),
        "init": args.init or None,
        "cardPoolHash": manifest.get("cardPoolHash"),
        "trainSamples": len(train_indices),
        "valSamples": len(val_indices),
        "epochs": args.epochs,
        "batchSize": args.batch_size,
        "lr": args.lr,
        "advantageScale": args.advantage_scale,
        "rewardBaseline": reward_baseline,
        "bestEpoch": best_epoch,
        "bestValTop1": best_top1,
        "finalSaved": final_saved,
        "finalEpoch": final_epoch,
        "finalValTop1": final_top1,
        "seconds": round(time.time() - started, 2),
        "modelParams": int(sum(p.numel() for p in model.parameters())),
        "history": history,
        "artifacts": {
            "weights": str(json_path),
            "checkpoint": str(pt_path),
            "finalWeights": str(final_weights_path),
            "finalCheckpoint": str(final_pt_path),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"bestEpoch": best_epoch, "bestValTop1": best_top1,
                      "report": str(report_path), "weights": str(json_path)}, ensure_ascii=False))
    return 0


class _SubsetDataset:
    def __init__(self, base: NnBcDataset, indices: list[int]) -> None:
        self._base = base
        self._indices = indices

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self._base[self._indices[index]]


if __name__ == "__main__":
    sys.exit(main())
