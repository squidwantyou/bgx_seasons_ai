#!/usr/bin/env python3
"""PPO-clip trainer for the Seasons NN policy (T9.21).

Behavior data comes from `pnpm selfplay:shards --all` shards: every record is
one self-play decision whose conditional choice was sampled by the behavior
policy (manifest `sampling`: top-k + temperature) and whose `labelReward` is
the acting seat's terminal score margin.  AWR treated this reward as a static
sample weight; PPO also reuses the behavior-policy log-probability so the
gradient is a clipped importance-ratio policy gradient with a value baseline
(the model's existing `value` head) instead of plain weighted imitation.

Behavior recovery.  The shard record does not store the behavior log-prob, so
this trainer recomputes it from the reference (initial) weights: run the
reference model, take its top-k candidates with the same tie-break as TS
(`score` desc, then candidate index asc) and softmax at the manifest
temperature.  Because the behavior policy only ever sampled inside that
state-dependent top-k support, PPO is optimised over the same fixed support
(the support is recomputed once from the frozen reference model).  A chosen
action that falls outside the recomputed support (float32/float64 drift or an
exact score tie) is added to the support so the example stays trainable; the
count of such cases is reported.

Objective (per decision, no multi-step bootstrap; terminal reward only):
    ratio = exp(log pi_theta(a|s) - log pi_old(a|s))
    L_policy = -min(ratio * A, clamp(ratio, 1-eps, 1+eps) * A)
    A = reward - V(s)            (batch-normalised when --normalize-advantage)
    L_value = 0.5 * (V(s) - reward)^2
    L = L_policy + value_coef * L_value - entropy_coef * H(pi_theta)
rewards are standardised by the train-split mean/std of `--reward`
(score = terminal margin, win = +1/-1/0, mixed = average of both z-scores).

Optional human-data mix: `--bc-shards DIR --bc-coef 0.25` adds a masked
cross-entropy auxiliary loss on a separate human BC shard batch (no PPO ratio
or value term for those records), keeping the policy anchored to human play
while it optimises the self-play PPO objective.

The exported weights keep the engine's model format (`tools/nn/model.py`
`export_weight_file`) and stay usable by `NnPolicy.decide` (argmax over all
candidates).  PPO val top-1 is only an imitation diagnostic, not strength:
run `pnpm nn:strength` before any deployment decision.

Usage (on the training host with PyTorch):
    python3 tools/nn/train_ppo.py \
        --shards data/nn/selfplay-awr-shards \
        --out data/nn/ppo-model \
        --card-table data/nn/card_table.json \
        --epochs 6 --batch-size 128 --lr 1e-4 \
        --device cuda --cache-shards 0
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dataset import (  # noqa: E402
    NnBcDataset,
    collate_batch,
    iter_shard_records,
    load_card_table,
    read_manifest,
)


def build_model(card_table: dict[str, Any], device: "Any", seed: int) -> "Any":
    import torch

    from model import NnModel

    torch.manual_seed(seed)
    return NnModel(card_table).to(device)


def load_weight_model(path: str, card_table: dict[str, Any], device: "Any") -> "Any":
    import torch

    from model import NnModel

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return NnModel.from_weight_payload(payload, card_table, dtype=torch.float32, device=device)


def move_batch(batch: dict[str, Any], device: "Any") -> dict[str, Any]:
    import torch

    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def win_value(margin: float) -> float:
    if margin > 0:
        return 1.0
    if margin < 0:
        return -1.0
    return 0.0


def reward_stats(dataset: NnBcDataset, limit: int) -> dict[str, float]:
    """Mean/std of score margin and win indicator over the train split."""
    count = 0
    margin_sum = 0.0
    margin_sq = 0.0
    win_sum = 0.0
    win_sq = 0.0
    wins = 0
    draws = 0
    stop = False
    for shard in dataset.shard_files:
        for record in iter_shard_records(shard):
            margin = float(record.get("labelReward", 0.0))
            win = win_value(margin)
            count += 1
            margin_sum += margin
            margin_sq += margin * margin
            win_sum += win
            win_sq += win * win
            if win > 0:
                wins += 1
            elif win == 0:
                draws += 1
            if limit and count >= limit:
                stop = True
                break
        if stop:
            break
    if count == 0:
        raise SystemExit("train split has no records")
    margin_mean = margin_sum / count
    win_mean = win_sum / count
    return {
        "count": float(count),
        "marginMean": margin_mean,
        "marginStd": max(1e-6, math.sqrt(max(0.0, margin_sq / count - margin_mean * margin_mean))),
        "winMean": win_mean,
        "winStd": max(1e-6, math.sqrt(max(0.0, win_sq / count - win_mean * win_mean))),
        "wins": float(wins),
        "draws": float(draws),
    }


def batch_rewards(batch: dict[str, Any], mode: str, stats: dict[str, float]) -> tuple["Any", "Any"]:
    """Return (training reward, raw win indicator)."""
    import torch

    margin = batch["label_reward"].float()
    win = torch.sign(margin)
    if mode == "score":
        z = (margin - stats["marginMean"]) / stats["marginStd"]
    elif mode == "win":
        z = (win - stats["winMean"]) / stats["winStd"]
    elif mode == "mixed":
        z_score = (margin - stats["marginMean"]) / stats["marginStd"]
        z_win = (win - stats["winMean"]) / stats["winStd"]
        z = (z_score + z_win) / math.sqrt(2.0)
    else:
        raise ValueError(f"unknown --reward mode: {mode}")
    return z, win


def precompute_behavior(
    dataset: NnBcDataset,
    card_table: dict[str, Any],
    ref_model: "Any",
    device: "Any",
    batch_size: int,
    top_k: int,
    temperature: float,
    limit: int,
) -> dict[str, Any]:
    """Recover the behavior top-k support and log-prob for every record.

    Returns CPU tensors aligned with the dataset's index order:
      old_logp      float32 [N]
      topk_index    long    [N, K]   (only when top_k > 0)
      missed        int              chosen action outside the recomputed top-k
    """
    import torch

    n = min(len(dataset), limit) if limit else len(dataset)
    old_logp = torch.empty(n, dtype=torch.float32)
    topk_index = torch.empty((n, top_k), dtype=torch.long) if top_k > 0 else None
    missed = 0
    started = time.time()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            records = [dataset[i] for i in range(start, end)]
            batch = move_batch(collate_batch(records, card_table), device)
            scores = ref_model.forward(batch)["scores"]
            valid = batch["action_mask"]
            labels = batch["human_index"]
            finite = torch.isfinite(scores)
            masked = scores.masked_fill(~valid | ~finite, float("-inf"))
            if top_k > 0:
                k = min(top_k, masked.size(1))
                # TS tie-break: score desc, then candidate index asc.
                order = masked.cpu().argsort(dim=-1, descending=True, stable=True)
                idx = order[:, :k].to(device)
                support = torch.zeros_like(valid)
                support.scatter_(1, idx, True)
                in_support = support.gather(1, labels.view(-1, 1)).squeeze(1)
                missed += int((~in_support).sum())
                support.scatter_(1, labels.view(-1, 1), True)
                if topk_index is not None and k == top_k:
                    topk_index[start:end] = idx.cpu()
            else:
                support = valid
            logits = masked.masked_fill(~support, float("-inf")) / temperature
            logp = torch.log_softmax(logits, dim=-1)
            old_logp[start:end] = logp.gather(1, labels.view(-1, 1)).squeeze(1).cpu()
    print(json.dumps({
        "phase": "behaviorPrecompute",
        "samples": n,
        "topK": top_k,
        "temperature": temperature,
        "missedChosenInTopK": missed,
        "seconds": round(time.time() - started, 2),
    }, ensure_ascii=False), flush=True)
    return {"old_logp": old_logp, "topk_index": topk_index, "missed": missed, "samples": n}


def build_support(
    action_mask: "Any",
    topk_index: "Any" | None,
    labels: "Any",
) -> "Any":
    """Fixed behavior support: reference top-k plus the chosen action."""
    import torch

    if topk_index is None:
        return action_mask
    support = torch.zeros_like(action_mask)
    support.scatter_(1, topk_index, True)
    support.scatter_(1, labels.view(-1, 1), True)
    return support


def apply_policy_mask(scores: "Any", support: "Any") -> "Any":
    import torch

    finite = torch.isfinite(scores)
    return scores.masked_fill(~support | ~finite, float("-inf"))


def evaluate(
    model: "Any",
    dataset: NnBcDataset,
    card_table: dict[str, Any],
    device: "Any",
    batch_size: int,
    mode: str,
    stats: dict[str, float],
    limit: int,
    max_batches: int | None,
) -> dict[str, Any]:
    import torch

    model.eval()
    total = 0
    correct = 0
    reward_sum = 0.0
    win_sum = 0.0
    value_sum = 0.0
    value_err = 0.0
    batches = 0
    n = min(len(dataset), limit) if limit else len(dataset)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            records = [dataset[i] for i in range(start, end)]
            batch = move_batch(collate_batch(records, card_table), device)
            output = model.forward(batch)
            scores = output["scores"]
            masked = scores.masked_fill(~batch["action_mask"], float("-inf"))
            predicted = masked.argmax(dim=-1)
            labels = batch["human_index"]
            reward, win = batch_rewards(batch, mode, stats)
            value = output["value"].float()
            total += int(labels.numel())
            correct += int((predicted == labels).sum())
            reward_sum += float(reward.sum())
            win_sum += float(win.sum())
            value_sum += float(value.sum())
            value_err += float(((value - reward) ** 2).sum())
            batches += 1
            if max_batches is not None and batches >= max_batches:
                break
    mean_reward = reward_sum / max(1, total)
    mean_value = value_sum / max(1, total)
    return {
        "samples": total,
        "top1": correct / total if total else 0.0,
        "meanReward": mean_reward,
        "winRate": win_sum / max(1, total),
        "meanValue": mean_value,
        "valueMse": value_err / max(1, total),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PPO-clip trainer for the Seasons NN policy")
    parser.add_argument("--shards", default="data/nn/selfplay-awr-shards")
    parser.add_argument("--bc-shards", default="",
                        help="optional human BC shard dir for an auxiliary CE loss")
    parser.add_argument("--bc-coef", type=float, default=0.0,
                        help="weight of the auxiliary human BC CE loss (0 = disabled)")
    parser.add_argument("--bc-batch-size", type=int, default=0,
                        help="human BC batch size (0 = --batch-size)")
    parser.add_argument("--out", default="data/nn/ppo-model")
    parser.add_argument("--card-table", default="data/nn/card_table.json")
    parser.add_argument("--init", default="",
                        help="behavior/reference weights (default: manifest `weights`)")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--kl-coef", type=float, default=0.0,
                        help="optional mean(old_logp - new_logp) penalty")
    parser.add_argument("--reward", choices=("score", "win", "mixed"), default="score")
    parser.add_argument("--normalize-advantage", type=int, default=1,
                        help="1 = per-batch mean/std normalisation of advantages")
    parser.add_argument("--reward-baseline", type=float, default=None,
                        help="override normalised-reward baseline (default 0)")
    parser.add_argument("--old-topk", type=int, default=-1,
                        help="-1 = read manifest sampling.topK; 0 = full candidate support")
    parser.add_argument("--old-temp", type=float, default=-1.0,
                        help="-1 = read manifest sampling.temperature")
    parser.add_argument("--lr-min-ratio", type=float, default=0.1,
                        help="linear decay floor as a fraction of --lr")
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--max-val-batches", type=int, default=0,
                        help="0 = full val split")
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--cache-shards", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    train_set = NnBcDataset(args.shards, "train", cache_size=args.cache_shards)
    val_set = NnBcDataset(args.shards, "val", cache_size=args.cache_shards)
    card_table = load_card_table(args.card_table)
    bc_set = None
    if args.bc_shards and args.bc_coef > 0.0:
        bc_set = NnBcDataset(args.bc_shards, "train", cache_size=args.cache_shards)
        if card_table.get("cardPoolHash") != bc_set.manifest.get("cardPoolHash"):
            raise SystemExit(
                f"card table cardPoolHash {card_table.get('cardPoolHash')} != BC shard manifest "
                f"{bc_set.manifest.get('cardPoolHash')}"
            )
    bc_batch_size = args.bc_batch_size if args.bc_batch_size > 0 else args.batch_size
    manifest = train_set.manifest
    if card_table.get("cardPoolHash") != manifest.get("cardPoolHash"):
        raise SystemExit(
            f"card table cardPoolHash {card_table.get('cardPoolHash')} != shard manifest "
            f"{manifest.get('cardPoolHash')}"
        )
    sampling = manifest.get("sampling") or {}
    old_topk = args.old_topk if args.old_topk >= 0 else int(sampling.get("topK", 0))
    old_temp = args.old_temp if args.old_temp > 0 else float(sampling.get("temperature", 1.0))
    if old_topk < 0 or old_temp <= 0:
        raise SystemExit(f"invalid behavior sampling: topK={old_topk} temperature={old_temp}")
    init_path = args.init or str(manifest.get("weights") or "")
    if not init_path:
        raise SystemExit("need --init or manifest.weights to recover the behavior policy")
    if not Path(init_path).exists():
        raise SystemExit(f"init weights not found: {init_path}")
    if args.dry_run:
        print(json.dumps({
            "shards": args.shards,
            "trainSamples": len(train_set),
            "valSamples": len(val_set),
            "cardPoolHash": manifest.get("cardPoolHash"),
            "init": init_path,
            "behaviorTopK": old_topk,
            "behaviorTemperature": old_temp,
            "reward": args.reward,
            "bcShards": args.bc_shards or None,
            "bcCoef": args.bc_coef,
            "bcTrainSamples": len(bc_set) if bc_set is not None else 0,
        }, ensure_ascii=False, indent=2))
        return 0

    try:
        import torch
        import torch.nn.functional as F
        from model import NnModel  # noqa: F401
    except ImportError as error:
        raise SystemExit(
            f"PyTorch 未安装（{error}）；train_ppo.py 需要 torch + tools/nn/model.py。"
        ) from error

    device = torch.device(args.device)
    model = load_weight_model(init_path, card_table, device)
    # The value head was never trained by BC; start it at V=0 so the first
    # advantages are pure rewards instead of noise.
    with torch.no_grad():
        model.value.fc2.weight.zero_()
        model.value.fc2.bias.zero_()
    ref_model = load_weight_model(init_path, card_table, device)
    ref_model.eval()
    for parameter in ref_model.parameters():
        parameter.requires_grad_(False)

    train_indices = list(range(min(len(train_set), args.limit_train or len(train_set))))
    val_indices = list(range(min(len(val_set), args.limit_val or len(val_set))))
    stats = reward_stats(train_set, args.limit_train)
    baseline = 0.0 if args.reward_baseline is None else float(args.reward_baseline)

    behavior = precompute_behavior(
        train_set, card_table, ref_model, device,
        batch_size=args.batch_size, top_k=old_topk, temperature=old_temp,
        limit=args.limit_train,
    )
    old_logp = behavior["old_logp"]
    topk_index = behavior["topk_index"]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_indices) / args.batch_size))
    total_steps = steps_per_epoch * args.epochs

    def lr_lambda(step: int) -> float:
        if total_steps <= 1:
            return 1.0
        progress = min(1.0, step / total_steps)
        return args.lr_min_ratio + (1.0 - args.lr_min_ratio) * (1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    rng = torch.Generator()
    rng.manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "ppo-report.json"
    json_path = out_dir / "ppo-model.json"
    pt_path = out_dir / "ppo-model.pt"
    best_json_path = out_dir / "ppo-model-best.json"
    best_pt_path = out_dir / "ppo-model-best.pt"

    history: list[dict[str, Any]] = []
    best_top1 = -1.0
    best_epoch = -1
    started = time.time()
    optimizer_step = 0
    max_val_batches = None if args.max_val_batches == 0 else args.max_val_batches

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.time()
        order = torch.randperm(len(train_indices), generator=rng).tolist()
        bc_order = torch.randperm(len(bc_set), generator=rng).tolist() if bc_set is not None else []
        bc_ptr = 0
        totals = {
            "loss": 0.0,
            "policyLoss": 0.0,
            "valueLoss": 0.0,
            "bcLoss": 0.0,
            "entropy": 0.0,
            "approxKl": 0.0,
            "clipFraction": 0.0,
            "ratioMean": 0.0,
            "advantageMean": 0.0,
            "rewardMean": 0.0,
            "winRate": 0.0,
            "batches": 0,
            "samples": 0,
        }
        for start in range(0, len(order), args.batch_size):
            chunk_indices = [train_indices[i] for i in order[start:start + args.batch_size]]
            records = [train_set[i] for i in chunk_indices]
            batch = move_batch(collate_batch(records, card_table), device)
            labels = batch["human_index"]
            support = build_support(
                batch["action_mask"],
                None if topk_index is None else topk_index[torch.tensor(chunk_indices)].to(device),
                labels,
            )
            step_old_logp = old_logp[torch.tensor(chunk_indices)].to(device)
            reward, win = batch_rewards(batch, args.reward, stats)
            optimizer.zero_grad(set_to_none=True)
            output = model.forward(batch)
            scores = apply_policy_mask(output["scores"], support)
            logp_all = F.log_softmax(scores / old_temp, dim=-1)
            new_logp = logp_all.gather(1, labels.view(-1, 1)).squeeze(1)
            value = output["value"].float()
            advantage = (reward - value.detach() - baseline)
            if args.normalize_advantage and advantage.numel() > 1:
                advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
            log_ratio = new_logp - step_old_logp
            ratio = torch.exp(log_ratio.clamp(-20.0, 20.0))
            clipped = torch.clamp(ratio, 1.0 - args.clip_ratio, 1.0 + args.clip_ratio)
            policy_loss = -torch.min(ratio * advantage, clipped * advantage).mean()
            value_loss = 0.5 * F.mse_loss(value, reward)
            probs = torch.exp(logp_all)
            entropy = -(probs * torch.where(torch.isfinite(logp_all), logp_all, torch.zeros_like(logp_all))).sum(-1).mean()
            kl = (step_old_logp - new_logp).mean()
            loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy + args.kl_coef * kl
            bc_loss_value = 0.0
            if bc_set is not None:
                bc_chunk: list[int] = []
                while len(bc_chunk) < bc_batch_size:
                    if bc_ptr >= len(bc_order):
                        bc_order = torch.randperm(len(bc_set), generator=rng).tolist()
                        bc_ptr = 0
                    take = min(bc_batch_size - len(bc_chunk), len(bc_order) - bc_ptr)
                    bc_chunk.extend(bc_order[bc_ptr:bc_ptr + take])
                    bc_ptr += take
                bc_records = [bc_set[i] for i in bc_chunk]
                bc_batch = move_batch(collate_batch(bc_records, card_table), device)
                bc_output = model.forward(bc_batch)
                bc_scores = bc_output["scores"].masked_fill(~bc_batch["action_mask"], float("-inf"))
                bc_loss = F.nll_loss(F.log_softmax(bc_scores, dim=-1), bc_batch["human_index"])
                bc_loss_value = float(bc_loss.detach())
                loss = loss + args.bc_coef * bc_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
            scheduler.step()
            optimizer_step += 1

            with torch.no_grad():
                totals["loss"] += float(loss.detach())
                totals["policyLoss"] += float(policy_loss.detach())
                totals["valueLoss"] += float(value_loss.detach())
                totals["bcLoss"] += bc_loss_value
                totals["entropy"] += float(entropy.detach())
                totals["approxKl"] += float(((ratio - 1.0) - log_ratio).mean().detach())
                totals["clipFraction"] += float((torch.abs(ratio - 1.0) > args.clip_ratio).float().mean())
                totals["ratioMean"] += float(ratio.mean())
                totals["advantageMean"] += float(advantage.mean())
                totals["rewardMean"] += float(reward.mean())
                totals["winRate"] += float(win.mean())
                totals["batches"] += 1
                totals["samples"] += len(chunk_indices)

        batches = max(1, totals["batches"])
        entry: dict[str, Any] = {
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "train": {key: (value if key in ("batches", "samples") else round(value / batches, 6))
                      for key, value in totals.items()},
            "seconds": round(time.time() - epoch_started, 2),
        }
        if args.eval_every and epoch % args.eval_every == 0:
            metrics = evaluate(
                model, val_set, card_table, device, args.batch_size,
                args.reward, stats, args.limit_val, max_val_batches,
            )
            entry["val"] = {key: (value if key == "samples" else round(value, 6))
                            for key, value in metrics.items()}
            if metrics["top1"] > best_top1:
                best_top1 = metrics["top1"]
                best_epoch = epoch
                torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                            "cardPoolHash": manifest.get("cardPoolHash")}, best_pt_path)
                payload = model.export_weight_file(
                    manifest["cardPoolHash"],
                    {"source": "ppo", "epoch": epoch, "valTop1": metrics["top1"],
                     "seed": args.seed, "behavior": init_path,
                     "behaviorTopK": old_topk, "behaviorTemperature": old_temp},
                )
                best_json_path.write_text(
                    json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                    encoding="utf-8",
                )
        history.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)

    final_epoch = history[-1]["epoch"] if history else args.epochs
    torch.save({"state_dict": model.state_dict(), "epoch": final_epoch,
                "cardPoolHash": manifest.get("cardPoolHash")}, pt_path)
    final_payload = model.export_weight_file(
        manifest["cardPoolHash"],
        {"source": "ppo", "epoch": final_epoch, "seed": args.seed, "behavior": init_path,
         "behaviorTopK": old_topk, "behaviorTemperature": old_temp, "final": True},
    )
    json_path.write_text(
        json.dumps(final_payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )

    report = {
        "shards": str(args.shards),
        "init": init_path,
        "cardPoolHash": manifest.get("cardPoolHash"),
        "trainSamples": len(train_indices),
        "valSamples": len(val_indices),
        "epochs": args.epochs,
        "optimizerSteps": optimizer_step,
        "batchSize": args.batch_size,
        "lr": args.lr,
        "lrMinRatio": args.lr_min_ratio,
        "clipRatio": args.clip_ratio,
        "valueCoef": args.value_coef,
        "entropyCoef": args.entropy_coef,
        "klCoef": args.kl_coef,
        "reward": args.reward,
        "bcShards": str(args.bc_shards) if bc_set is not None else None,
        "bcCoef": args.bc_coef,
        "bcBatchSize": bc_batch_size if bc_set is not None else 0,
        "bcTrainSamples": len(bc_set) if bc_set is not None else 0,
        "rewardBaseline": baseline,
        "normalizeAdvantage": bool(args.normalize_advantage),
        "behaviorTopK": old_topk,
        "behaviorTemperature": old_temp,
        "behaviorMissedChosenInTopK": behavior["missed"],
        "rewardStats": stats,
        "bestEpoch": best_epoch,
        "bestValTop1": best_top1 if best_epoch > 0 else None,
        "finalEpoch": final_epoch,
        "seconds": round(time.time() - started, 2),
        "modelParams": int(sum(parameter.numel() for parameter in model.parameters())),
        "history": history,
        "artifacts": {
            "weights": str(json_path),
            "checkpoint": str(pt_path),
            "bestWeights": str(best_json_path),
            "bestCheckpoint": str(best_pt_path),
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "bestEpoch": best_epoch,
        "bestValTop1": best_top1 if best_epoch > 0 else None,
        "finalEpoch": final_epoch,
        "report": str(report_path),
        "weights": str(json_path),
    }, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
