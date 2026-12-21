#!/usr/bin/env python3
"""M1 PyTorch 模型：与 `src/nn/model.ts` 同一套前向（TS 推理侧 / Python 训练侧）。

本文件只依赖 `torch`，本机（无 torch/numpy、3.7G 内存）不安装它，因此这里
**没有在本机执行过**；外部训练环境（torch>=2.1）可直接 import。

契约：
- 参数名/形状与 `src/nn/model.ts` 的 `nnModelParamSpec()` 一一对应，`state_dict`
  可直接导出为 TS 能读取的权重文件（`export_weight_file`）。
- 输入是 `collate()` 产出的 batch 字典（已在 `nn_model_ref.py` 的 fixture 格式上
  对齐：`{cardTable, weights, cases:[{id,state,actions,context?}]}`）。
- 前向返回 6 个字段：state/value/scores/actionEmbeddings/deltas/terminalScoreParts，
  与 TS 一致；实际候选数之外的行由 `action_mask` 标记，训练时自行 mask。

CLI（用于外部环境对拍，输出格式与 `scripts/nn_model_ref.py` 相同）:
    python3 tools/nn/model.py --input fixture.json --output out.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F

NN_MODEL_VERSION = 1
TOKEN_DIM = 64
HEADS = 4
HEAD_DIM = TOKEN_DIM // HEADS
FFN_DIM = 128
LAYERS = 2
STATE_DIM = 128
ACTION_DIM = 96
BILINEAR_RANK = 32
LAYER_NORM_EPS = 1e-5

CARD_REGIONS = (
    "hand",
    "self_played",
    "opp_played",
    "draft_pack",
    "drafted",
    "library",
    "otus",
)
REGION_PADDING = 7
REGION_ROWS = 8
TOKEN_TYPES = ("card", "player", "global", "dice", "history", "choice")
CARD_STATIC_DIM = 20
CARD_DYNAMIC_DIM = 16

FLOAT32 = torch.float32
FLOAT64 = torch.float64


def card_vocabulary(card_table: dict[str, Any]) -> dict[int, tuple[int, int, int]]:
    """按 `nnCardTable()` 的词表把 cardIndex 映射为 (type,timing,effect) 索引（1-based，0=unknown）。"""
    vocab = card_table.get("vocab") or {}
    card_types = list(vocab.get("cardTypes") or [])
    triggers = list(vocab.get("triggers") or [])
    effects = list(vocab.get("effectKeys") or [])

    def index(values: list[str], value: Any) -> int:
        if not value:
            return 0
        try:
            return values.index(value) + 1
        except ValueError:
            return 0

    result: dict[int, tuple[int, int, int]] = {}
    for card in card_table.get("cards") or []:
        result[int(card["cardIndex"])] = (
            index(card_types, card.get("type")),
            index(triggers, card.get("trigger")),
            index(effects, card.get("effectKey")),
        )
    return result


def context_from_global(global_features: Sequence[float]) -> tuple[int, int]:
    """与 TS `nnModelContextFromState` 相同的反推（省略 context 时使用）。"""
    values = [float(value) for value in (global_features or [])]
    season = max(0, min(3, math.floor((values[2] if len(values) > 2 else 0.0) * 3 + 0.5)))
    best = -math.inf
    phase = 0
    for index in range(4):
        value = values[8 + index] if len(values) > 8 + index else 0.0
        if value > best:
            best = value
            phase = index
    return season, phase


def _pad_vector(values: Sequence[Any] | None, length: int, fill: float = 0.0) -> list[float]:
    result = [float(value) for value in list(values or [])[:length]]
    if len(result) < length:
        result.extend([fill] * (length - len(result)))
    return result


def collate(
    cases: Sequence[dict[str, Any]],
    card_table: dict[str, Any],
    device: torch.device | str | None = None,
    dtype: torch.dtype = FLOAT32,
) -> dict[str, torch.Tensor]:
    """把 fixture 的 cases（每个含 state/actions/context?）拼成一个 padded batch。"""
    if not cases:
        raise ValueError("collate: cases 不能为空")
    vocabulary = card_vocabulary(card_table)

    card_width = max(1, max(len((case.get("state") or {}).get("cardTokens") or []) for case in cases))
    player_width = max(1, max(len((case.get("state") or {}).get("playerTokens") or []) for case in cases))
    dice_width = max(1, max(len((case.get("state") or {}).get("diceTokens") or []) for case in cases))
    history_width = max(1, max(len((case.get("state") or {}).get("historyTokens") or []) for case in cases))
    reference_width = max(
        1,
        max(
            (
                len(action.get("cardRefs") or [])
                for case in cases
                for action in (case.get("actions") or [])
            ),
            default=0,
        ),
    )
    action_width = max(1, max(len(case.get("actions") or []) for case in cases))

    card_index_rows: list[list[list[int]]] = []
    card_static_rows: list[list[list[float]]] = []
    card_dynamic_rows: list[list[list[float]]] = []
    card_region_rows: list[list[int]] = []
    card_mask_rows: list[list[bool]] = []
    player_rows: list[list[list[float]]] = []
    player_mask_rows: list[list[bool]] = []
    global_rows: list[list[float]] = []
    dice_rows: list[list[list[float]]] = []
    dice_mask_rows: list[list[bool]] = []
    history_rows: list[list[list[float]]] = []
    history_mask_rows: list[list[bool]] = []
    choice_rows: list[list[float]] = []
    season_rows: list[int] = []
    phase_rows: list[int] = []
    action_type_rows: list[list[int]] = []
    action_refs_rows: list[list[list[int]]] = []
    action_refs_mask_rows: list[list[list[bool]]] = []
    action_params_rows: list[list[list[float]]] = []
    action_phi_rows: list[list[list[float]]] = []
    action_mask_rows: list[list[bool]] = []

    for case in cases:
        state = case.get("state") or {}
        cards = state.get("cardTokens") or []

        index_list: list[list[int]] = []
        static_list: list[list[float]] = []
        dynamic_list: list[list[float]] = []
        region_list: list[int] = []
        mask_list: list[bool] = []
        for token in cards:
            card_index = int(token.get("cardIndex") or 0)
            type_index, timing_index, effect_index = vocabulary.get(card_index, (0, 0, 0))
            index_list.append([card_index, type_index, timing_index, effect_index])
            static_list.append(_pad_vector(token.get("static"), CARD_STATIC_DIM))
            dynamic_list.append(_pad_vector(token.get("dynamic"), CARD_DYNAMIC_DIM))
            region = token.get("region")
            region_list.append(CARD_REGIONS.index(region) if region in CARD_REGIONS else REGION_PADDING)
            mask_list.append(True)
        while len(index_list) < card_width:
            index_list.append([0, 0, 0, 0])
            static_list.append([0.0] * CARD_STATIC_DIM)
            dynamic_list.append([0.0] * CARD_DYNAMIC_DIM)
            region_list.append(REGION_PADDING)
            mask_list.append(False)
        card_index_rows.append(index_list)
        card_static_rows.append(static_list)
        card_dynamic_rows.append(dynamic_list)
        card_region_rows.append(region_list)
        card_mask_rows.append(mask_list)

        players = state.get("playerTokens") or []
        player_list = [_pad_vector(player.get("features"), 16) for player in players]
        player_mask = [True] * len(player_list)
        while len(player_list) < player_width:
            player_list.append([0.0] * 16)
            player_mask.append(False)
        player_rows.append(player_list)
        player_mask_rows.append(player_mask)

        global_features = _pad_vector(state.get("globalFeatures"), 64)
        global_rows.append(global_features)
        choice_rows.append(_pad_vector(state.get("choiceContext"), 16))

        dice = state.get("diceTokens") or []
        dice_list = [_pad_vector(die.get("features"), 12) for die in dice]
        dice_mask = [True] * len(dice_list)
        while len(dice_list) < dice_width:
            dice_list.append([0.0] * 12)
            dice_mask.append(False)
        dice_rows.append(dice_list)
        dice_mask_rows.append(dice_mask)

        history = state.get("historyTokens") or []
        history_list = [_pad_vector(entry.get("features"), 16) for entry in history]
        history_mask = [True] * len(history_list)
        while len(history_list) < history_width:
            history_list.append([0.0] * 16)
            history_mask.append(False)
        history_rows.append(history_list)
        history_mask_rows.append(history_mask)

        context = case.get("context")
        if context is None:
            season, phase = context_from_global(global_features)
        else:
            season = int(context.get("seasonIndex") or 0)
            phase = int(context.get("phaseIndex") or 0)
        season_rows.append(max(0, min(3, season)))
        phase_rows.append(max(0, min(3, phase)))

        actions = case.get("actions") or []
        type_list: list[int] = []
        refs_list: list[list[int]] = []
        refs_mask_list: list[list[bool]] = []
        params_list: list[list[float]] = []
        phi_list: list[list[float]] = []
        action_mask: list[bool] = []
        for action in actions:
            type_list.append(int(action.get("typeIndex") or 0))
            refs = [int(value) for value in (action.get("cardRefs") or [])]
            refs_row = refs[:reference_width]
            refs_mask_row = [0 <= ref < len(cards) for ref in refs_row]
            while len(refs_row) < reference_width:
                refs_row.append(0)
                refs_mask_row.append(False)
            refs_list.append(refs_row)
            refs_mask_list.append(refs_mask_row)
            params_list.append(_pad_vector(action.get("params"), 24))
            phi_list.append(_pad_vector(action.get("phi"), 16))
            action_mask.append(True)
        while len(type_list) < action_width:
            type_list.append(0)
            refs_list.append([0] * reference_width)
            refs_mask_list.append([False] * reference_width)
            params_list.append([0.0] * 24)
            phi_list.append([0.0] * 16)
            action_mask.append(False)
        action_type_rows.append(type_list)
        action_refs_rows.append(refs_list)
        action_refs_mask_rows.append(refs_mask_list)
        action_params_rows.append(params_list)
        action_phi_rows.append(phi_list)
        action_mask_rows.append(action_mask)

    def long_tensor(values: Any) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.long, device=device)

    def float_tensor(values: Any) -> torch.Tensor:
        return torch.tensor(values, dtype=dtype, device=device)

    def bool_tensor(values: Any) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.bool, device=device)

    return {
        "card_index": long_tensor(card_index_rows),
        "card_static": float_tensor(card_static_rows),
        "card_dynamic": float_tensor(card_dynamic_rows),
        "card_region": long_tensor(card_region_rows),
        "card_mask": bool_tensor(card_mask_rows),
        "player": float_tensor(player_rows),
        "player_mask": bool_tensor(player_mask_rows),
        "global_features": float_tensor(global_rows),
        "dice": float_tensor(dice_rows),
        "dice_mask": bool_tensor(dice_mask_rows),
        "history": float_tensor(history_rows),
        "history_mask": bool_tensor(history_mask_rows),
        "choice": float_tensor(choice_rows),
        "season": long_tensor(season_rows),
        "phase": long_tensor(phase_rows),
        "action_type": long_tensor(action_type_rows),
        "action_refs": long_tensor(action_refs_rows),
        "action_refs_mask": bool_tensor(action_refs_mask_rows),
        "action_params": float_tensor(action_params_rows),
        "action_phi": float_tensor(action_phi_rows),
        "action_mask": bool_tensor(action_mask_rows),
    }


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q = nn.Linear(TOKEN_DIM, TOKEN_DIM)
        self.k = nn.Linear(TOKEN_DIM, TOKEN_DIM)
        self.v = nn.Linear(TOKEN_DIM, TOKEN_DIM)
        self.o = nn.Linear(TOKEN_DIM, TOKEN_DIM)


class _FeedForward(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(TOKEN_DIM, FFN_DIM)
        self.fc2 = nn.Linear(FFN_DIM, TOKEN_DIM)


class _EncoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(TOKEN_DIM, eps=LAYER_NORM_EPS)
        self.attn = _Attention()
        self.ln2 = nn.LayerNorm(TOKEN_DIM, eps=LAYER_NORM_EPS)
        self.ffn = _FeedForward()
        self.film = nn.Parameter(torch.zeros(16, 128))


class _Pool(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.zeros(TOKEN_DIM))
        self.proj = nn.Linear(TOKEN_DIM * 3, STATE_DIM)


class _ValueHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(STATE_DIM, 64)
        self.fc2 = nn.Linear(64, 1)


class NnModel(nn.Module):
    """与 `src/nn/model.ts` 对应的 PyTorch 模型（参数名就是权重文件的键）。"""

    def __init__(self, card_table: dict[str, Any]) -> None:
        super().__init__()
        vocab = card_table.get("vocab") or {}
        cards = card_table.get("cards") or []
        self.card_rows = len(cards) + 1
        self.action_rows = len(vocab.get("actionTypes") or []) + 1

        self.card_id_emb = nn.Embedding(self.card_rows, 24)
        self.card_type_emb = nn.Embedding(len(vocab.get("cardTypes") or []) + 1, 8)
        self.card_timing_emb = nn.Embedding(len(vocab.get("triggers") or []) + 1, 8)
        self.card_effect_emb = nn.Embedding(len(vocab.get("effectKeys") or []) + 1, 16)
        self.card_static_fc1 = nn.Linear(CARD_STATIC_DIM, 32)
        self.card_static_fc2 = nn.Linear(32, 32)
        self.card_dynamic_fc1 = nn.Linear(CARD_DYNAMIC_DIM, 32)
        self.card_dynamic_fc2 = nn.Linear(32, 32)
        self.card_merge = nn.Linear(120, TOKEN_DIM)

        self.player_fc1 = nn.Linear(16, 64)
        self.player_fc2 = nn.Linear(64, 64)
        self.global_fc1 = nn.Linear(64, 64)
        self.global_fc2 = nn.Linear(64, 64)
        self.dice_fc1 = nn.Linear(12, 32)
        self.dice_fc2 = nn.Linear(32, 64)
        self.history_fc1 = nn.Linear(16, 32)
        self.history_fc2 = nn.Linear(32, 64)
        self.choice_fc = nn.Linear(16, 64)

        self.token_type_emb = nn.Embedding(len(TOKEN_TYPES), TOKEN_DIM)
        self.region_emb = nn.Embedding(REGION_ROWS, TOKEN_DIM)
        self.layers = nn.ModuleList([_EncoderLayer() for _ in range(LAYERS)])

        self.pool = _Pool()
        self.value = _ValueHead()

        self.action_type_emb = nn.Embedding(self.action_rows, 16)
        self.action_fc1 = nn.Linear(184, ACTION_DIM)
        self.action_fc2 = nn.Linear(ACTION_DIM, ACTION_DIM)
        self.score_type_bias = nn.Parameter(torch.zeros(self.action_rows))
        self.score_ws = nn.Linear(STATE_DIM, BILINEAR_RANK, bias=False)
        self.score_wa = nn.Linear(ACTION_DIM, BILINEAR_RANK, bias=False)
        self.score_mlp_fc1 = nn.Linear(240, 128)
        self.score_mlp_fc2 = nn.Linear(128, 1)

        self.aux_delta_fc1 = nn.Linear(240, 64)
        self.aux_delta_fc2 = nn.Linear(64, 8)
        self.aux_score_fc1 = nn.Linear(STATE_DIM, 64)
        self.aux_score_fc2 = nn.Linear(64, 5)

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        weight = self.card_id_emb.weight
        device = weight.device
        dtype = weight.dtype

        def floats(name: str) -> torch.Tensor:
            return batch[name].to(device=device, dtype=dtype)

        def longs(name: str) -> torch.Tensor:
            return batch[name].to(device=device).long()

        def bools(name: str) -> torch.Tensor:
            return batch[name].to(device=device).bool()

        card_index = longs("card_index")
        card_static = floats("card_static")
        card_dynamic = floats("card_dynamic")
        card_region = longs("card_region")
        card_mask = bools("card_mask")
        batch_size = card_index.shape[0]

        card_id = F.embedding(card_index[..., 0].clamp(0, self.card_rows - 1), self.card_id_emb.weight)
        card_type = F.embedding(card_index[..., 1].clamp(0, self.card_type_emb.num_embeddings - 1), self.card_type_emb.weight)
        card_timing = F.embedding(card_index[..., 2].clamp(0, self.card_timing_emb.num_embeddings - 1), self.card_timing_emb.weight)
        card_effect = F.embedding(card_index[..., 3].clamp(0, self.card_effect_emb.num_embeddings - 1), self.card_effect_emb.weight)
        static_out = self.card_static_fc2(F.relu(self.card_static_fc1(card_static)))
        dynamic_out = self.card_dynamic_fc2(F.relu(self.card_dynamic_fc1(card_dynamic)))
        card_tokens = self.card_merge(torch.cat([card_id, card_type, card_timing, card_effect, static_out, dynamic_out], dim=-1))
        card_tokens = card_tokens + self.token_type_emb.weight[0] + F.embedding(card_region, self.region_emb.weight)

        player_tokens = self.player_fc2(F.relu(self.player_fc1(floats("player"))))
        player_tokens = player_tokens + self.token_type_emb.weight[1] + self.region_emb.weight[REGION_PADDING]

        global_tokens = self.global_fc2(F.relu(self.global_fc1(floats("global_features"))))
        global_tokens = global_tokens.unsqueeze(1) + self.token_type_emb.weight[2] + self.region_emb.weight[REGION_PADDING]

        dice_tokens = self.dice_fc2(F.relu(self.dice_fc1(floats("dice"))))
        dice_tokens = dice_tokens + self.token_type_emb.weight[3] + self.region_emb.weight[REGION_PADDING]

        history_tokens = self.history_fc2(F.relu(self.history_fc1(floats("history"))))
        history_tokens = history_tokens + self.token_type_emb.weight[4] + self.region_emb.weight[REGION_PADDING]

        choice_tokens = self.choice_fc(floats("choice"))
        choice_tokens = choice_tokens.unsqueeze(1) + self.token_type_emb.weight[5] + self.region_emb.weight[REGION_PADDING]

        tokens = torch.cat(
            [card_tokens, player_tokens, global_tokens, dice_tokens, history_tokens, choice_tokens],
            dim=1,
        )
        token_mask = torch.cat(
            [
                card_mask,
                bools("player_mask"),
                torch.ones(batch_size, 1, dtype=torch.bool, device=device),
                bools("dice_mask"),
                bools("history_mask"),
                torch.ones(batch_size, 1, dtype=torch.bool, device=device),
            ],
            dim=1,
        )

        season = longs("season").clamp(0, 3)
        phase = longs("phase").clamp(0, 3)
        combo = season * 4 + phase

        for layer in self.layers:
            normalized = layer.ln1(tokens)
            total = normalized.shape[1]
            q = layer.attn.q(normalized).view(batch_size, total, HEADS, HEAD_DIM).transpose(1, 2)
            k = layer.attn.k(normalized).view(batch_size, total, HEADS, HEAD_DIM).transpose(1, 2)
            v = layer.attn.v(normalized).view(batch_size, total, HEADS, HEAD_DIM).transpose(1, 2)
            attention = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(HEAD_DIM)
            attention = attention.masked_fill(~token_mask[:, None, None, :], float("-inf"))
            attention = torch.softmax(attention, dim=-1)
            attention = torch.nan_to_num(attention, nan=0.0)
            context = torch.matmul(attention, v).transpose(1, 2).reshape(batch_size, total, TOKEN_DIM)
            tokens = tokens + layer.attn.o(context)

            normalized = layer.ln2(tokens)
            tokens = tokens + layer.ffn.fc2(F.relu(layer.ffn.fc1(normalized)))

            film = layer.film[combo]
            gamma = film[:, :TOKEN_DIM].unsqueeze(1)
            beta = film[:, TOKEN_DIM:].unsqueeze(1)
            tokens = tokens * (1.0 + gamma) + beta

        pooled_scores = (tokens * self.pool.query).sum(dim=-1) / math.sqrt(TOKEN_DIM)
        pooled_scores = pooled_scores.masked_fill(~token_mask, float("-inf"))
        weights = torch.softmax(pooled_scores, dim=1)
        weights = torch.nan_to_num(weights, nan=0.0)
        attended = (tokens * weights.unsqueeze(-1)).sum(dim=1)

        # 与 TS `createNnModel` / `scripts/nn_model_ref.py` 一致：卡牌 mean/max
        # 取的是经过全部 transformer 层之后的 token，而不是输入编码 token。
        card_token_count = card_tokens.shape[1]
        card_tokens_out = tokens[:, :card_token_count, :]
        card_count = card_mask.sum(dim=1, keepdim=True)
        card_mean = (card_tokens_out * card_mask.unsqueeze(-1)).sum(dim=1) / card_count.clamp(min=1)
        card_mean = torch.where(card_mask.any(dim=1, keepdim=True), card_mean, torch.zeros_like(card_mean))
        card_max = card_tokens_out.masked_fill(~card_mask.unsqueeze(-1), float("-inf")).max(dim=1).values
        card_max = torch.where(card_mask.any(dim=1, keepdim=True), card_max, torch.zeros_like(card_max))
        state = self.pool.proj(torch.cat([attended, card_mean, card_max], dim=-1))

        value = self.value.fc2(F.relu(self.value.fc1(state))).squeeze(-1)
        terminal_score_parts = self.aux_score_fc2(F.relu(self.aux_score_fc1(state)))

        action_type = longs("action_type").clamp(0, self.action_rows - 1)
        type_embedding = self.action_type_emb(action_type)
        action_refs = longs("action_refs")
        action_refs_mask = bools("action_refs_mask")
        action_mask = bools("action_mask")
        action_params = floats("action_params")
        action_phi = floats("action_phi")

        action_count = action_type.shape[1]
        valid_refs = action_refs_mask & action_mask.unsqueeze(-1) & (action_refs >= 0) & (action_refs < card_token_count)
        safe_refs = action_refs.clamp(0, max(card_token_count - 1, 0))
        expanded_tokens = tokens[:, :card_token_count, :].unsqueeze(1).expand(batch_size, action_count, -1, -1)
        gathered = torch.gather(
            expanded_tokens,
            dim=2,
            index=safe_refs.unsqueeze(-1).expand(-1, -1, -1, TOKEN_DIM),
        )
        valid_float = valid_refs.unsqueeze(-1).to(dtype)
        ref_counts = valid_float.sum(dim=2)
        reference_mean = (gathered * valid_float).sum(dim=2) / ref_counts.clamp(min=1)
        reference_mean = torch.where(ref_counts.unsqueeze(-1) > 0, reference_mean, torch.zeros_like(reference_mean))
        reference_max = gathered.masked_fill(~valid_refs.unsqueeze(-1), float("-inf")).max(dim=2).values
        reference_max = torch.where(ref_counts.unsqueeze(-1) > 0, reference_max, torch.zeros_like(reference_max))
        reference = torch.cat([reference_mean, reference_max], dim=-1)

        action_input = torch.cat([type_embedding, reference, action_params, action_phi], dim=-1)
        action_embedding = self.action_fc2(F.relu(self.action_fc1(action_input)))

        state_projection = self.score_ws(state)
        action_projection = self.score_wa(action_embedding)
        interaction = (state_projection.unsqueeze(1) * action_projection).sum(dim=-1) / math.sqrt(BILINEAR_RANK)
        scoring_input = torch.cat(
            [state.unsqueeze(1).expand(-1, action_count, -1), action_embedding, action_phi],
            dim=-1,
        )
        mlp_score = self.score_mlp_fc2(F.relu(self.score_mlp_fc1(scoring_input))).squeeze(-1)
        scores = self.score_type_bias[action_type] + interaction + mlp_score
        deltas = self.aux_delta_fc2(F.relu(self.aux_delta_fc1(scoring_input)))

        return {
            "state": state,
            "value": value,
            "scores": scores,
            "actionEmbeddings": action_embedding,
            "deltas": deltas,
            "terminalScoreParts": terminal_score_parts,
        }

    @classmethod
    def from_weight_payload(
        cls,
        payload: dict[str, Any],
        card_table: dict[str, Any],
        dtype: torch.dtype = FLOAT32,
        device: torch.device | str | None = None,
    ) -> "NnModel":
        expected_hash = payload.get("cardPoolHash")
        if expected_hash is not None and expected_hash != card_table.get("cardPoolHash"):
            raise ValueError(
                f"cardPoolHash mismatch: weights {expected_hash} vs card table {card_table.get('cardPoolHash')}"
            )
        parameters = payload.get("parameters", payload)
        model = cls(card_table)
        model = model.to(device=device, dtype=dtype)
        state: dict[str, torch.Tensor] = {}
        for name, entry in parameters.items():
            tensor = torch.tensor(entry["data"], dtype=dtype, device=device).reshape(entry["shape"])
            state[name] = tensor
        model.load_state_dict(state, strict=True)
        return model

    def export_weight_file(
        self,
        card_pool_hash: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        parameters: dict[str, dict[str, Any]] = {}
        for name, tensor in self.state_dict().items():
            data = tensor.detach().to(device="cpu", dtype=FLOAT32).reshape(-1).tolist()
            parameters[name] = {"shape": list(tensor.shape), "data": [float(value) for value in data]}
        return {
            "version": NN_MODEL_VERSION,
            "cardPoolHash": card_pool_hash,
            "config": {
                "tokenDim": TOKEN_DIM,
                "heads": HEADS,
                "ffnDim": FFN_DIM,
                "layers": LAYERS,
                "stateDim": STATE_DIM,
                "actionDim": ACTION_DIM,
                "bilinearRank": BILINEAR_RANK,
                "parameterCount": self.parameter_count(),
            },
            "metadata": metadata or {},
            "parameters": parameters,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="PyTorch 前向，输出格式与 scripts/nn_model_ref.py 相同")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    args = parser.parse_args()

    fixture = json.loads(Path(args.input).read_text())
    card_table = fixture["cardTable"]
    weights = fixture["weights"]
    dtype = FLOAT64 if args.dtype == "float64" else FLOAT32
    model = NnModel.from_weight_payload(weights, card_table, dtype=dtype)
    cases = fixture.get("cases") or []
    batch = collate(cases, card_table, dtype=dtype)
    with torch.no_grad():
        output = model(batch)

    results = []
    for index, case in enumerate(cases):
        action_count = len(case.get("actions") or [])
        results.append(
            {
                "id": case.get("id"),
                "output": {
                    "state": output["state"][index].tolist(),
                    "value": float(output["value"][index].item()),
                    "scores": output["scores"][index][:action_count].tolist(),
                    "actionEmbeddings": output["actionEmbeddings"][index][:action_count].tolist(),
                    "deltas": output["deltas"][index][:action_count].tolist(),
                    "terminalScoreParts": output["terminalScoreParts"][index].tolist(),
                },
            }
        )
    payload = json.dumps({"cardTableHash": card_table.get("cardPoolHash"), "results": results}, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(payload)
    else:
        print(payload)


if __name__ == "__main__":
    main()
