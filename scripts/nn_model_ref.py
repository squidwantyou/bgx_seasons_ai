#!/usr/bin/env python3
"""M1 神经网络模型：纯 stdlib 参考前向（TS 推理侧的对拍基准）。

对应 `src/nn/model.ts`。本机没有 torch/numpy，因此这里只依赖标准库，
逐步复刻同一个前向；训练用的 PyTorch 模型在 `tools/nn/model.py`。

CLI:
    python3 scripts/nn_model_ref.py --input fixture.json --output out.json

fixture.json:
    {
      "cardTable": {...},              # 可选，--card-table 优先
      "weights": {"parameters": {...}}, # 权重文件或直接张量字典
      "cases": [{"id": ..., "state": {...}, "actions": [...], "context": {...}}]
    }

输出与 TS `NnModel.forward` 相同的字段（state/value/scores/...）。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

LAYER_NORM_EPS = 1e-5
TOKEN_DIM = 64
HEADS = 4
HEAD_DIM = TOKEN_DIM // HEADS
FFN_DIM = 128
LAYERS = 2
BILINEAR_RANK = 32
CARD_REGIONS = [
    "hand",
    "self_played",
    "opp_played",
    "draft_pack",
    "drafted",
    "library",
    "otus",
]
REGION_PADDING = 7
TOKEN_TYPES = ["card", "player", "global", "dice", "history", "choice"]


def load_tensors(payload: dict[str, Any]) -> dict[str, tuple[list[int], list[float]]]:
    params = payload.get("parameters", payload)
    tensors: dict[str, tuple[list[int], list[float]]] = {}
    for name, entry in params.items():
        if not isinstance(entry, dict):
            continue
        shape = entry.get("shape")
        data = entry.get("data")
        if isinstance(shape, list) and isinstance(data, list):
            tensors[name] = (shape, data)
    return tensors


def tensor(weights: dict[str, tuple[list[int], list[float]]], name: str) -> tuple[list[int], list[float]]:
    return weights[name]


def linear(
    weights: dict[str, tuple[list[int], list[float]]],
    name: str,
    x: list[float],
) -> list[float]:
    weight_shape, weight_data = tensor(weights, name + ".weight")
    out_dim = weight_shape[0]
    in_dim = weight_shape[1]
    bias_entry = weights.get(name + ".bias")
    bias = bias_entry[1] if bias_entry is not None else None
    out: list[float] = []
    for row in range(out_dim):
        total = float(bias[row]) if bias is not None else 0.0
        offset = row * in_dim
        for index in range(in_dim):
            total += float(weight_data[offset + index]) * (x[index] if index < len(x) else 0.0)
        out.append(total)
    return out


def relu(values: list[float]) -> list[float]:
    return [value if value > 0 else 0.0 for value in values]


def add(a: list[float], b: list[float]) -> list[float]:
    return [value + (b[index] if index < len(b) else 0.0) for index, value in enumerate(a)]


def layer_norm(x: list[float], gamma: list[float], beta: list[float]) -> list[float]:
    size = len(x)
    mean = sum(x) / size
    variance = sum((value - mean) ** 2 for value in x) / size
    inverse = 1.0 / math.sqrt(variance + LAYER_NORM_EPS)
    return [
        (value - mean) * inverse * (gamma[index] if index < len(gamma) else 1.0)
        + (beta[index] if index < len(beta) else 0.0)
        for index, value in enumerate(x)
    ]


def softmax(values: list[float]) -> list[float]:
    maximum = max(values)
    exps = [math.exp(value - maximum) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def dot(a: list[float], b: list[float]) -> float:
    return sum(value * (b[index] if index < len(b) else 0.0) for index, value in enumerate(a))


def embedding_row(
    weights: dict[str, tuple[list[int], list[float]]],
    name: str,
    index: int,
) -> list[float]:
    shape, data = tensor(weights, name)
    rows = shape[0]
    dim = shape[1]
    row = max(0, min(rows - 1, int(index)))
    offset = row * dim
    return [float(value) for value in data[offset : offset + dim]]


def vocab_index(values: list[str], value: Any) -> int:
    if not value:
        return 0
    try:
        return values.index(value) + 1
    except ValueError:
        return 0


def card_vocabulary(table: dict[str, Any]) -> dict[int, tuple[int, int, int]]:
    vocab = table.get("vocab") or {}
    card_types = vocab.get("cardTypes") or []
    triggers = vocab.get("triggers") or []
    effects = vocab.get("effectKeys") or []
    result: dict[int, tuple[int, int, int]] = {}
    for card in table.get("cards") or []:
        result[int(card["cardIndex"])] = (
            vocab_index(card_types, card.get("type")),
            vocab_index(triggers, card.get("trigger")),
            vocab_index(effects, card.get("effectKey")),
        )
    return result


def card_token_vector(
    weights: dict[str, tuple[list[int], list[float]]],
    token: dict[str, Any],
    vocabulary: dict[int, tuple[int, int, int]],
) -> list[float]:
    card_index = int(token.get("cardIndex") or 0)
    type_index, timing_index, effect_index = vocabulary.get(card_index, (0, 0, 0))
    static_hidden = relu(linear(weights, "card_static_fc1", [float(v) for v in token.get("static") or []]))
    static_out = linear(weights, "card_static_fc2", static_hidden)
    dynamic_hidden = relu(linear(weights, "card_dynamic_fc1", [float(v) for v in token.get("dynamic") or []]))
    dynamic_out = linear(weights, "card_dynamic_fc2", dynamic_hidden)
    features = (
        embedding_row(weights, "card_id_emb.weight", card_index)
        + embedding_row(weights, "card_type_emb.weight", type_index)
        + embedding_row(weights, "card_timing_emb.weight", timing_index)
        + embedding_row(weights, "card_effect_emb.weight", effect_index)
        + static_out
        + dynamic_out
    )
    return linear(weights, "card_merge", features)


def add_type_and_region(
    weights: dict[str, tuple[list[int], list[float]]],
    vector: list[float],
    type_index: int,
    region_index: int,
) -> list[float]:
    type_embedding = embedding_row(weights, "token_type_emb.weight", type_index)
    region_embedding = embedding_row(weights, "region_emb.weight", region_index)
    return [
        value
        + (type_embedding[index] if index < len(type_embedding) else 0.0)
        + (region_embedding[index] if index < len(region_embedding) else 0.0)
        for index, value in enumerate(vector)
    ]


def assemble_tokens(
    weights: dict[str, tuple[list[int], list[float]]],
    state: dict[str, Any],
    vocabulary: dict[int, tuple[int, int, int]],
) -> tuple[list[list[float]], int]:
    tokens: list[list[float]] = []
    for card in state.get("cardTokens") or []:
        region = card.get("region")
        region_index = CARD_REGIONS.index(region) if region in CARD_REGIONS else REGION_PADDING
        tokens.append(
            add_type_and_region(
                weights,
                card_token_vector(weights, card, vocabulary),
                TOKEN_TYPES.index("card"),
                region_index,
            )
        )
    card_count = len(tokens)

    for player in state.get("playerTokens") or []:
        hidden = relu(linear(weights, "player_fc1", [float(v) for v in player.get("features") or []]))
        vector = linear(weights, "player_fc2", hidden)
        tokens.append(add_type_and_region(weights, vector, TOKEN_TYPES.index("player"), REGION_PADDING))

    hidden = relu(linear(weights, "global_fc1", [float(v) for v in state.get("globalFeatures") or []]))
    vector = linear(weights, "global_fc2", hidden)
    tokens.append(add_type_and_region(weights, vector, TOKEN_TYPES.index("global"), REGION_PADDING))

    for die in state.get("diceTokens") or []:
        hidden = relu(linear(weights, "dice_fc1", [float(v) for v in die.get("features") or []]))
        vector = linear(weights, "dice_fc2", hidden)
        tokens.append(add_type_and_region(weights, vector, TOKEN_TYPES.index("dice"), REGION_PADDING))

    for history in state.get("historyTokens") or []:
        hidden = relu(linear(weights, "history_fc1", [float(v) for v in history.get("features") or []]))
        vector = linear(weights, "history_fc2", hidden)
        tokens.append(add_type_and_region(weights, vector, TOKEN_TYPES.index("history"), REGION_PADDING))

    vector = linear(weights, "choice_fc", [float(v) for v in state.get("choiceContext") or []])
    tokens.append(add_type_and_region(weights, vector, TOKEN_TYPES.index("choice"), REGION_PADDING))
    return tokens, card_count


def attention_block(
    weights: dict[str, tuple[list[int], list[float]]],
    prefix: str,
    normalized: list[list[float]],
) -> list[list[float]]:
    q = [linear(weights, prefix + ".attn.q", vector) for vector in normalized]
    k = [linear(weights, prefix + ".attn.k", vector) for vector in normalized]
    v = [linear(weights, prefix + ".attn.v", vector) for vector in normalized]
    count = len(normalized)
    scale = 1.0 / math.sqrt(HEAD_DIM)
    outputs: list[list[float]] = []
    for index in range(count):
        query = q[index]
        concatenated = [0.0] * TOKEN_DIM
        for head in range(HEADS):
            offset = head * HEAD_DIM
            scores = []
            for other in range(count):
                key = k[other]
                total = 0.0
                for d in range(HEAD_DIM):
                    total += query[offset + d] * key[offset + d]
                scores.append(total * scale)
            probabilities = softmax(scores)
            for other in range(count):
                weight = probabilities[other]
                value = v[other]
                for d in range(HEAD_DIM):
                    concatenated[offset + d] += weight * value[offset + d]
        outputs.append(concatenated)
    return [linear(weights, prefix + ".attn.o", vector) for vector in outputs]


def transformer_forward(
    weights: dict[str, tuple[list[int], list[float]]],
    input_tokens: list[list[float]],
    context: dict[str, Any],
) -> list[list[float]]:
    tokens = [list(vector) for vector in input_tokens]
    season = max(0, min(3, int(math.floor(float(context.get("seasonIndex", 0))))))
    phase = max(0, min(3, int(math.floor(float(context.get("phaseIndex", 0))))))
    combo = season * 4 + phase

    for layer in range(LAYERS):
        prefix = f"layers.{layer}"
        ln1_weight, ln1_bias = tensor(weights, prefix + ".ln1.weight")[1], tensor(weights, prefix + ".ln1.bias")[1]
        ln2_weight, ln2_bias = tensor(weights, prefix + ".ln2.weight")[1], tensor(weights, prefix + ".ln2.bias")[1]
        normalized1 = [layer_norm(vector, ln1_weight, ln1_bias) for vector in tokens]
        attended = attention_block(weights, prefix, normalized1)
        tokens = [add(vector, attended[index]) for index, vector in enumerate(tokens)]
        normalized2 = [layer_norm(vector, ln2_weight, ln2_bias) for vector in tokens]
        new_tokens = []
        for index, vector in enumerate(tokens):
            hidden = relu(linear(weights, prefix + ".ffn.fc1", normalized2[index]))
            output = linear(weights, prefix + ".ffn.fc2", hidden)
            new_tokens.append(add(vector, output))
        tokens = new_tokens
        film_shape, film_data = tensor(weights, prefix + ".film")
        row = combo * film_shape[1]
        tokens = [
            [
                value * (1.0 + float(film_data[row + dim])) + float(film_data[row + 64 + dim])
                for dim, value in enumerate(vector)
            ]
            for vector in tokens
        ]
    return tokens


def pool_state(
    weights: dict[str, tuple[list[int], list[float]]],
    tokens: list[list[float]],
    card_count: int,
) -> list[float]:
    query = tensor(weights, "pool.query")[1]
    scale = 1.0 / math.sqrt(TOKEN_DIM)
    scores = [dot(vector, query) * scale for vector in tokens]
    attention = softmax(scores)
    attended = [0.0] * TOKEN_DIM
    for index, vector in enumerate(tokens):
        weight = attention[index]
        for dim in range(TOKEN_DIM):
            attended[dim] += weight * vector[dim]

    mean = [0.0] * TOKEN_DIM
    maximum = [-math.inf] * TOKEN_DIM
    if card_count > 0:
        for index in range(card_count):
            vector = tokens[index]
            for dim in range(TOKEN_DIM):
                mean[dim] += vector[dim]
                if vector[dim] > maximum[dim]:
                    maximum[dim] = vector[dim]
        mean = [value / card_count for value in mean]
    else:
        maximum = [0.0] * TOKEN_DIM
    return linear(weights, "pool.proj", attended + mean + maximum)


def card_reference_features(
    tokens: list[list[float]],
    card_count: int,
    card_refs: list[int],
) -> list[float]:
    references = []
    for ref in card_refs:
        if not isinstance(ref, int) or ref < 0 or ref >= card_count:
            continue
        references.append(tokens[ref])
    mean = [0.0] * TOKEN_DIM
    maximum = [-math.inf] * TOKEN_DIM
    if not references:
        maximum = [0.0] * TOKEN_DIM
    else:
        for vector in references:
            for dim in range(TOKEN_DIM):
                mean[dim] += vector[dim]
                if vector[dim] > maximum[dim]:
                    maximum[dim] = vector[dim]
        mean = [value / len(references) for value in mean]
    return mean + maximum


def action_embedding(
    weights: dict[str, tuple[list[int], list[float]]],
    action: dict[str, Any],
    state_tokens: list[list[float]],
    card_count: int,
) -> list[float]:
    type_embedding = embedding_row(weights, "action_type_emb.weight", int(action.get("typeIndex") or 0))
    reference = card_reference_features(
        state_tokens,
        card_count,
        [int(ref) for ref in action.get("cardRefs") or []],
    )
    params = [float(v) for v in action.get("params") or []]
    params = (params + [0.0] * 24)[:24]
    phi = [float(v) for v in action.get("phi") or []]
    phi = (phi + [0.0] * 16)[:16]
    input_features = type_embedding + reference + params + phi
    hidden = relu(linear(weights, "action_fc1", input_features))
    return linear(weights, "action_fc2", hidden)


def derive_context(state: dict[str, Any]) -> dict[str, int]:
    features = state.get("globalFeatures") or []
    value = float(features[2]) if len(features) > 2 else 0.0
    season = max(0, min(3, int(math.floor(value * 3 + 0.5))))
    phase = 0
    best = -math.inf
    for index in range(4):
        current = float(features[8 + index]) if len(features) > 8 + index else 0.0
        if current > best:
            best = current
            phase = index
    return {"seasonIndex": season, "phaseIndex": phase}


def forward_case(
    weights: dict[str, tuple[list[int], list[float]]],
    vocabulary: dict[int, tuple[int, int, int]],
    case: dict[str, Any],
) -> dict[str, Any]:
    state = case["state"]
    context = case.get("context") or derive_context(state)
    tokens, card_count = assemble_tokens(weights, state, vocabulary)
    state_tokens = transformer_forward(weights, tokens, context)
    pooled = pool_state(weights, state_tokens, card_count)

    value_hidden = relu(linear(weights, "value.fc1", pooled))
    value = linear(weights, "value.fc2", value_hidden)[0]
    terminal_hidden = relu(linear(weights, "aux_score_fc1", pooled))
    terminal_parts = linear(weights, "aux_score_fc2", terminal_hidden)
    type_bias = tensor(weights, "score_type_bias")[1]

    action_embeddings: list[list[float]] = []
    scores: list[float] = []
    deltas: list[list[float]] = []
    for action in case.get("actions") or []:
        embedding = action_embedding(weights, action, state_tokens, card_count)
        action_embeddings.append(embedding)
        state_projection = linear(weights, "score_ws", pooled)
        action_projection = linear(weights, "score_wa", embedding)
        interaction = sum(state_projection[i] * action_projection[i] for i in range(BILINEAR_RANK))
        interaction /= math.sqrt(BILINEAR_RANK)
        phi = [float(v) for v in action.get("phi") or []]
        phi = (phi + [0.0] * 16)[:16]
        scoring_input = pooled + embedding + phi
        score_hidden = relu(linear(weights, "score_mlp_fc1", scoring_input))
        mlp_score = linear(weights, "score_mlp_fc2", score_hidden)[0]
        type_index = int(action.get("typeIndex") or 0)
        type_index = max(0, min(len(type_bias) - 1, type_index))
        scores.append(float(type_bias[type_index]) + interaction + mlp_score)
        delta_hidden = relu(linear(weights, "aux_delta_fc1", scoring_input))
        deltas.append(linear(weights, "aux_delta_fc2", delta_hidden))

    return {
        "state": pooled,
        "value": value,
        "scores": scores,
        "actionEmbeddings": action_embeddings,
        "deltas": deltas,
        "terminalScoreParts": terminal_parts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--card-table")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    payload = json.loads(Path(args.input).read_text())
    if args.card_table:
        table_payload = json.loads(Path(args.card_table).read_text())
    else:
        table_payload = payload["cardTable"]
    weights = load_tensors(payload["weights"])
    vocabulary = card_vocabulary(table_payload)
    results = []
    for case in payload.get("cases") or []:
        results.append(
            {
                "id": case.get("id"),
                "output": forward_case(weights, vocabulary, case),
            }
        )
    output = {"cardTableHash": table_payload.get("cardPoolHash"), "results": results}
    text = json.dumps(output, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
