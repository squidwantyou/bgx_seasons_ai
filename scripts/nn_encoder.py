#!/usr/bin/env python3
"""Python mirror of src/nn/encoder.ts (M1 token encoder).

The card table/vocabulary comes from `nn:card-table` (a JSON dump of
src/nn/card-table.ts), so this file never re-declares card data. The vitest
parity test feeds a fixture with real A2 views and compares this encoder's
output field-by-field against the TS encoder.

CLI:
    python3 scripts/nn_encoder.py --card-table data/nn/card_table.json \
        --input fixture.json --output out.json

Input JSON: {"cardTable": {...}, "samples": [
    {"id": "...", "view": {...}, "seat": 0, "draftInfo": {...}|null,
     "actions": [{"action": {...}, "phi": [...]}]}]}
If --card-table is given it overrides the embedded table.
Output JSON: {"cardTableHash": "...", "results": [{"id": ..., "sample": {...}}]}
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

ELEMENTS = ("water", "air", "fire", "earth")
NN_PHASES = ("draft", "organize", "play", "ended")
NN_DICE_LETTERS = ("w", "s", "u", "f")
NN_PENDING_KINDS = (
    "branch",
    "card_list",
    "card_multi",
    "card_pick",
    "complete_month_move",
    "element_alloc",
    "element_multi",
    "element_pick",
    "energy_discard",
    "energy_swap",
    "finish_game",
    "finish_round",
    "finish_turn",
    "month_advance",
    "month_step",
    "multi_player_pick",
    "potion_effect",
    "round_end_player",
    "sacrifice_cards",
    "season_change_seat",
    "start_month",
    "steadfast_next",
    "summon_entry",
)
NN_LOG_TYPES = (
    "draft",
    "organize",
    "month",
    "summon",
    "activate",
    "transmute",
    "effect",
    "badge",
    "season",
    "choice",
    "score",
)
NN_TIMINGS = (
    "entry",
    "activation",
    "dice",
    "choice",
    "round_end",
    "season",
    "action",
)
NN_CARD_DYNAMIC_DIMENSIONS = 16


def is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def js_truthy(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0 and not math.isnan(value)
    if isinstance(value, str):
        return value != ""
    return True


def num_or_zero(value: Any) -> float:
    return value if is_num(value) else 0


def vocab_index(vocab: tuple[str, ...], value: Any) -> int:
    try:
        return vocab.index(value) + 1
    except ValueError:
        return 0


def element_counts_from(value: Any) -> list[float]:
    counts = [0.0, 0.0, 0.0, 0.0]
    if isinstance(value, str):
        index = ELEMENTS.index(value) if value in ELEMENTS else -1
        if index >= 0:
            counts[index] += 1
        return counts
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                index = ELEMENTS.index(item) if item in ELEMENTS else -1
                if index >= 0:
                    counts[index] += 1
            elif isinstance(item, dict) and isinstance(item.get("element"), str):
                index = ELEMENTS.index(item["element"]) if item["element"] in ELEMENTS else -1
                amount = item["count"] if is_num(item.get("count")) else 1
                if index >= 0:
                    counts[index] += amount
        return counts
    if isinstance(value, dict):
        for i, element in enumerate(ELEMENTS):
            raw = value.get(element)
            if is_num(raw):
                counts[i] = float(raw)
    return counts


def action_element_counts(action: dict[str, Any]) -> list[float]:
    action_type = action.get("type")
    if action_type in ("summon", "summon-otus"):
        return element_counts_from(action.get("paidElements"))
    if action_type == "use-badge":
        if action.get("badgeType") == 1:
            return element_counts_from(action.get("fromElements"))
        if action.get("badgeType") == 2 and action.get("element"):
            return element_counts_from(action.get("element"))
        return [0.0, 0.0, 0.0, 0.0]
    if action_type == "transmute":
        return element_counts_from(action.get("element"))
    if action_type == "transmute-batch":
        return element_counts_from(action.get("elements"))
    if action_type == "resolve-choice":
        return element_counts_from(action.get("choice"))
    return [0.0, 0.0, 0.0, 0.0]


def collect_action_card_uids(action: dict[str, Any]) -> list[float]:
    uids: list[float] = []

    def push(value: Any) -> None:
        if is_num(value) and math.isfinite(value):
            uids.append(value)

    def walk(value: Any) -> None:
        if is_num(value):
            push(value)
        elif isinstance(value, list):
            for item in value:
                walk(item)
        elif isinstance(value, dict):
            if is_num(value.get("uid")):
                push(value["uid"])
            if is_num(value.get("cardUid")):
                push(value["cardUid"])
            card_uids = value.get("cardUids")
            if isinstance(card_uids, list):
                for item in card_uids:
                    walk(item)

    if is_num(action.get("cardUid")):
        push(action["cardUid"])
    card_uids = action.get("cardUids")
    if isinstance(card_uids, list):
        for uid in card_uids:
            walk(uid)
    years = action.get("years")
    if isinstance(years, list):
        for year in years:
            if isinstance(year, list):
                for uid in year:
                    walk(uid)
    paid_sources = action.get("paidSources")
    if isinstance(paid_sources, list):
        for source in paid_sources:
            if isinstance(source, dict) and is_num(source.get("cardUid")):
                push(source["cardUid"])
    walk(action.get("choice"))
    return uids


class CardTable:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.by_id = {card["id"]: card for card in payload["cards"]}
        self.by_index = {card["cardIndex"]: card for card in payload["cards"]}
        self.constants = payload["constants"]
        self.badge_penalty = self.constants["badgePenalty"]
        self.hand_penalty = self.constants["handPenalty"]
        vocab = payload["vocab"]
        expected = {
            "actionTypes": NN_ACTION_TYPES,
            "pendingKinds": NN_PENDING_KINDS,
            "logTypes": NN_LOG_TYPES,
            "phases": NN_PHASES,
            "diceLetters": NN_DICE_LETTERS,
            "timings": NN_TIMINGS,
        }
        for key, value in expected.items():
            if tuple(vocab.get(key, ())) != value:
                raise ValueError(
                    f"vocab drift for {key}: card_table.json={vocab.get(key)!r} python={value!r}"
                )

    def entry_for_id(self, card_id: int) -> dict[str, Any] | None:
        return self.by_id.get(card_id)


def card_dynamic_features(card: dict[str, Any]) -> list[float]:
    stored = card.get("stored") or {}
    stored_total = sum(num_or_zero(stored.get(element)) for element in ELEMENTS)
    lock_sources = card.get("lockSources") or []
    lock_pending = (
        "lockedBy" in card and card.get("lockedBy") is not None
    )
    paid = card.get("paid") or []
    used_ability_keys = card.get("usedAbilityKeys") or []
    activation_errors = card.get("activationErrors") or {}
    features = [
        stored_total / 10,
        num_or_zero(stored.get("water")) / 5,
        num_or_zero(stored.get("air")) / 5,
        num_or_zero(stored.get("fire")) / 5,
        num_or_zero(stored.get("earth")) / 5,
        1.0 if js_truthy(card.get("used")) else 0.0,
        1.0 if len(lock_sources) > 0 or lock_pending else 0.0,
        len(lock_sources) / 4,
        num_or_zero(card.get("ravenTokens")) / 4,
        1.0 if js_truthy(card.get("trapArmed")) else 0.0,
        1.0 if "copyOf" in card else 0.0,
        len(paid) / 5,
        len(used_ability_keys) / 4,
        1.0 if js_truthy(card.get("summonError")) else 0.0,
        len(activation_errors) / 4,
        num_or_zero(card.get("jewels")) / 5,
    ]
    return features[:NN_CARD_DYNAMIC_DIMENSIONS]


def played_points(player: dict[str, Any], table: CardTable) -> float:
    total = 0.0
    for card in player.get("played") or []:
        card_id = card.get("printedId")
        if card_id is None:
            card_id = card.get("i")
        entry = table.entry_for_id(card_id)
        total += entry["points"] if entry else 0
    return total


def badge_penalty(badges_used: Any, table: CardTable) -> float:
    penalties = table.badge_penalty
    used = badges_used if is_num(badges_used) else 0
    index = max(0, min(used, len(penalties) - 1))
    return penalties[index] if 0 <= index < len(penalties) else 0


def player_features(
    view: dict[str, Any], player: dict[str, Any], seat: int
) -> list[float]:
    actor_seat = view.get("turnOwner")
    if actor_seat is None:
        actor_seat = view.get("currentPicker")
    energies = player.get("energies") or {}
    player_count = view["playerCount"]
    badges_used = num_or_zero(player.get("badgesUsed"))
    return [
        player["crystals"] / 100,
        player["gauge"] / 15,
        player["maxEnergy"] / 10,
        num_or_zero(energies.get("water")) / 10,
        num_or_zero(energies.get("air")) / 10,
        num_or_zero(energies.get("fire")) / 10,
        num_or_zero(energies.get("earth")) / 10,
        max(0, 4 - badges_used) / 4,
        player["handCount"] / 9,
        len(player.get("played") or []) / 15,
        player["libraryCount"] / 15,
        ((player["seat"] - seat + player_count) % player_count) / 4,
        1.0 if actor_seat == player["seat"] else 0.0,
        1.0 if view["startPlayer"] == player["seat"] else 0.0,
        num_or_zero(player.get("transmuteBonus")) / 4,
        num_or_zero(player.get("draftedCount")) / 9,
    ]


def global_features(
    view: dict[str, Any], seat: int, players: list[dict[str, Any]], table: CardTable
) -> list[float]:
    features = [0.0] * 64
    self_player = next((p for p in players if p["seat"] == seat), None)
    opponents = [p for p in players if p["seat"] != seat]
    features[0] = view["month"] / 36
    features[1] = view["year"] / 3
    features[2] = view["seasonIdx"] / 3
    features[3] = (view["month"] % 3) / 3
    features[4] = 1.0 if view["month"] >= 33 else 0.0
    features[5] = (35 - view["month"]) / 36
    features[6] = view["startPlayer"] / 4
    features[7] = view["playerCount"] / 4
    for i, phase in enumerate(NN_PHASES):
        features[8 + i] = 1.0 if view.get("phase") == phase else 0.0
    turn_owner = view.get("turnOwner")
    for i in range(4):
        features[12 + i] = 1.0 if turn_owner == i else 0.0
    features[16] = 1.0 if turn_owner is None else 0.0
    if self_player is not None:
        energies = self_player.get("energies") or {}
        features[17] = self_player["crystals"] / 100
        features[18] = self_player["gauge"] / 15
        features[19] = self_player["maxEnergy"] / 10
        features[20] = num_or_zero(energies.get("water")) / 10
        features[21] = num_or_zero(energies.get("air")) / 10
        features[22] = num_or_zero(energies.get("fire")) / 10
        features[23] = num_or_zero(energies.get("earth")) / 10
        features[24] = max(0, 4 - num_or_zero(self_player.get("badgesUsed"))) / 4
        features[25] = self_player["handCount"] / 9
        features[26] = len(self_player.get("played") or []) / 15
    features[27] = sum(p["crystals"] for p in opponents) / 100
    features[28] = sum(p["gauge"] for p in opponents) / 30
    features[29] = sum(p["maxEnergy"] for p in opponents) / 30
    for i, element in enumerate(ELEMENTS):
        features[30 + i] = (
            sum(num_or_zero((p.get("energies") or {}).get(element)) for p in opponents) / 20
        )
    features[34] = (
        sum(max(0, 4 - num_or_zero(p.get("badgesUsed"))) for p in opponents) / 8
    )
    features[35] = sum(p["handCount"] for p in opponents) / 27
    features[36] = sum(len(p.get("played") or []) for p in opponents) / 45
    features[37] = sum(p["libraryCount"] for p in opponents) / 45
    features[38] = sum(num_or_zero(p.get("transmuteBonus")) for p in opponents) / 8
    features[39] = sum(num_or_zero(p.get("draftedCount")) for p in opponents) / 27
    features[40] = len(opponents) / 3
    features[41] = 1.0 if js_truthy(view.get("teams")) else 0.0
    transmute_values = view.get("transmuteValues") or []
    for i, element in enumerate(ELEMENTS):
        item = next(
            (entry for entry in transmute_values if entry.get("element") == element), None
        )
        features[42 + i] = (item.get("value") if item else 0) / 3
    dice = view.get("dice") or []
    picked_dice = sum(
        1
        for die in dice
        if js_truthy(die.get("picked"))
        or ("pickedBy" in die and die.get("pickedBy") is not None)
    )
    features[46] = (len(dice) - picked_dice) / 5
    features[47] = picked_dice / 5
    features[48] = self_player["crystals"] / 100 if self_player else 0.0
    features[49] = played_points(self_player, table) / 50 if self_player else 0.0
    features[50] = (
        self_player["handCount"] * table.hand_penalty / 20 if self_player else 0.0
    )
    features[51] = (
        badge_penalty(self_player.get("badgesUsed"), table) / 20 if self_player else 0.0
    )
    features[52] = view["deckCount"] / 60
    features[53] = view["discardCount"] / 60
    features[54] = self_player["libraryCount"] / 15 if self_player else 0.0
    otus_pools = view.get("otusPools")
    if otus_pools:
        otus_count = sum(len(pool.get("cards") or []) for pool in otus_pools)
    else:
        otus_count = len(view.get("otusPool") or [])
    features[55] = otus_count / 9
    pending = view.get("pendingChoice")
    has_pending = js_truthy(pending)
    features[56] = 1.0 if has_pending else 0.0
    features[57] = (
        vocab_index(NN_PENDING_KINDS, pending.get("kind")) / len(NN_PENDING_KINDS)
        if has_pending
        else 0.0
    )
    features[58] = num_or_zero(view.get("pendingQueueCount")) / 8
    features[59] = 1.0 if js_truthy(view.get("myTurn")) else 0.0
    features[60] = 1.0 if js_truthy(view.get("canUndo")) else 0.0
    features[61] = 1.0 if js_truthy(view.get("canUseConsole")) else 0.0
    features[62] = (
        1.0 if has_pending and pending.get("choosingSeat") == seat else 0.0
    )
    features[63] = num_or_zero(view.get("draftRound")) / 9
    return features


def dice_features(view: dict[str, Any], die: dict[str, Any]) -> list[float]:
    features = [0.0] * 12
    letter = die.get("letter")
    if letter in NN_DICE_LETTERS:
        features[NN_DICE_LETTERS.index(letter)] = 1.0
    face = max(1, min(6, int(math.floor(die.get("face", 1)))))
    features[3 + face] = 1.0
    features[10] = num_or_zero(die.get("pip")) / 3
    features[11] = (
        1.0
        if js_truthy(die.get("picked"))
        or ("pickedBy" in die and die.get("pickedBy") is not None)
        else 0.0
    )
    return features


def history_features(
    view: dict[str, Any], seat: int, entry: dict[str, Any], table: CardTable
) -> list[float]:
    features = [0.0] * 16
    resolution = entry.get("resolution")
    res = resolution if isinstance(resolution, dict) else None
    features[0] = vocab_index(NN_LOG_TYPES, entry.get("t")) / len(NN_LOG_TYPES)
    if res is not None and "actor" in res:
        features[1] = 0.0 if res.get("actor") == seat else 1 / 2
    else:
        features[1] = 2 / 2
    source = res.get("source") if res else None
    if isinstance(source, dict) and source.get("cardId") is not None:
        card_id = source.get("cardId")
        card_entry = table.entry_for_id(card_id)
        features[2] = (card_entry["cardIndex"] if card_entry else 0) / 96
    if res and res.get("timing"):
        features[3] = vocab_index(NN_TIMINGS, res.get("timing")) / len(NN_TIMINGS)
    changes = (res.get("changes") or []) if res else []
    energy_delta = [0.0, 0.0, 0.0, 0.0]
    crystals = 0.0
    gauge = 0.0
    total_energy = 0.0
    badge = 0.0
    transmute = 0.0
    capacity = 0.0
    mark = 0.0
    for change in changes:
        resource = change.get("resource")
        delta = num_or_zero(change.get("delta"))
        if resource == "energy":
            element = change.get("element")
            index = ELEMENTS.index(element) if element in ELEMENTS else -1
            if index >= 0:
                energy_delta[index] += delta
            total_energy += delta
        elif resource == "crystals":
            crystals += delta
        elif resource == "gauge":
            gauge += delta
        elif resource == "badge":
            badge += delta
        elif resource == "transmute":
            transmute += delta
        elif resource == "capacity":
            capacity += delta
        elif resource == "mark":
            mark += 1
    for i in range(4):
        features[4 + i] = energy_delta[i] / 5
    features[8] = crystals / 10
    features[9] = gauge / 10
    features[10] = total_energy / 10
    features[11] = badge / 5
    features[12] = transmute / 5
    features[13] = capacity / 5
    features[14] = mark / 4
    features[15] = 1.0 if "resolution" in entry else 0.0
    return features


def choice_context_features(
    view: dict[str, Any], seat: int, draft_info: dict[str, Any] | None
) -> list[float]:
    pending = view.get("pendingChoice")
    has_pending = js_truthy(pending)
    options = (pending.get("options") if has_pending else None) or {}
    pending_cards = options.get("cards")
    return [
        1.0 if has_pending else 0.0,
        vocab_index(NN_PENDING_KINDS, pending.get("kind")) / len(NN_PENDING_KINDS)
        if has_pending
        else 0.0,
        num_or_zero(view.get("pendingQueueCount")) / 8,
        1.0 if js_truthy(view.get("myTurn")) else 0.0,
        1.0 if js_truthy(view.get("canUndo")) else 0.0,
        1.0 if js_truthy(view.get("canUseConsole")) else 0.0,
        1.0 if has_pending and pending.get("choosingSeat") == seat else 0.0,
        options.get("amount") / 10 if is_num(options.get("amount")) else 0.0,
        options.get("keep") / 9 if is_num(options.get("keep")) else 0.0,
        len(pending_cards) / 9 if isinstance(pending_cards, list) else 0.0,
        num_or_zero(view.get("draftRound")) / 9,
        len(draft_info.get("knownOpponentPicks") or []) / 8 if draft_info else 0.0,
        len(draft_info.get("knownDraftRemovals") or []) / 15 if draft_info else 0.0,
        num_or_zero(draft_info.get("unknownFirstPicks")) / 3 if draft_info else 0.0,
        1.0 if draft_info else 0.0,
        1.0 if view.get("phase") == "draft" else 0.0,
    ]


def encode_state(
    view: dict[str, Any],
    seat: int,
    draft_info: dict[str, Any] | None,
    table: CardTable,
) -> dict[str, Any]:
    players = sorted(view["players"], key=lambda player: player["seat"])
    card_tokens: list[dict[str, Any]] = []
    seen_uids: set[Any] = set()

    def add_cards(cards: Any, region: str, owner: int) -> None:
        if not cards:
            return
        for card in cards:
            uid = card.get("u")
            if uid in seen_uids:
                continue
            seen_uids.add(uid)
            card_id = card.get("printedId")
            if card_id is None:
                card_id = card.get("i")
            entry = table.entry_for_id(card_id)
            card_tokens.append(
                {
                    "region": region,
                    "owner": owner,
                    "cardIndex": entry["cardIndex"] if entry else 0,
                    "known": True,
                    "uid": uid,
                    "static": list(entry["static"]) if entry else [0.0] * 20,
                    "dynamic": card_dynamic_features(card),
                }
            )

    for player in players:
        if player["seat"] == seat:
            add_cards(player.get("hand"), "hand", 0)
            add_cards(player.get("played"), "self_played", 0)
            add_cards(player.get("library2"), "library", 0)
            add_cards(player.get("library3"), "library", 0)
            add_cards(player.get("draftHand"), "draft_pack", 0)
            if view.get("phase") in ("draft", "organize"):
                add_cards(player.get("drafted"), "drafted", 0)
        else:
            add_cards(player.get("played"), "opp_played", 1)
    otus_pools = view.get("otusPools")
    if otus_pools:
        for pool in otus_pools:
            add_cards(pool.get("cards"), "otus", 2)
    else:
        add_cards(view.get("otusPool"), "otus", 2)
    player_tokens = [
        {"seat": player["seat"], "features": player_features(view, player, seat)}
        for player in players
    ]
    dice_tokens = [
        {"dieId": die["id"], "features": dice_features(view, die)}
        for die in (view.get("dice") or [])[:5]
    ]
    history_tokens = [
        {"features": history_features(view, seat, entry, table)}
        for entry in (view.get("log") or [])[-8:]
    ]
    return {
        "cardTokens": card_tokens,
        "playerTokens": player_tokens,
        "globalFeatures": global_features(view, seat, players, table),
        "diceTokens": dice_tokens,
        "historyTokens": history_tokens,
        "choiceContext": choice_context_features(view, seat, draft_info),
    }


def encode_action(
    view: dict[str, Any],
    seat: int,
    action: dict[str, Any],
    phi: list[Any],
    state: dict[str, Any],
    table: CardTable,
) -> dict[str, Any]:
    uid_to_token: dict[Any, int] = {}
    token_card_index: dict[int, int] = {}
    for index, token in enumerate(state["cardTokens"]):
        if is_num(token.get("uid")) and token["uid"] > 0:
            uid_to_token[token["uid"]] = index
        token_card_index[index] = token["cardIndex"]

    unique_uids: list[Any] = []
    seen: set[Any] = set()
    for uid in collect_action_card_uids(action):
        if uid in seen:
            continue
        seen.add(uid)
        unique_uids.append(uid)
    card_refs = [uid_to_token[uid] for uid in unique_uids if uid in uid_to_token]

    params = [0.0] * 24
    element_counts = action_element_counts(action)
    for i in range(4):
        params[i] = element_counts[i] / 5
    paid_sources = action.get("paidSources")
    paid_sources = paid_sources if isinstance(paid_sources, list) else []
    if paid_sources:
        reserve = sum(
            1 for source in paid_sources if isinstance(source, dict) and source.get("source") == "reserve"
        )
        card = sum(
            1 for source in paid_sources if isinstance(source, dict) and source.get("source") == "card"
        )
        total = len(paid_sources)
        params[5] = reserve / total
        params[6] = card / total
        params[7] = total / 8
    choice = action.get("choice")
    choice_record = (
        choice if action.get("type") == "resolve-choice" and isinstance(choice, dict) else None
    )
    target_seat = None
    if is_num(action.get("seat")):
        target_seat = action.get("seat")
    elif choice_record is not None and is_num(choice_record.get("seat")):
        target_seat = choice_record.get("seat")
    elif js_truthy(view.get("pendingChoice")):
        target_seat = view["pendingChoice"].get("choosingSeat")
    if target_seat is not None and 0 <= target_seat < 4:
        params[8 + int(target_seat)] = 1.0
    die_index = 0
    action_type = action.get("type")
    if action_type == "draft-dice":
        die_index = action.get("dieIndex")
    elif action_type == "use-badge" and action.get("badgeType") == 4:
        die_index = action.get("dieId")
    if not is_num(die_index):
        die_index = 0
    params[12] = die_index / 8
    if action_type == "activate":
        token_index = uid_to_token.get(action.get("cardUid"))
        card_index = token_card_index.get(token_index) if token_index is not None else None
        entry = table.by_index.get(card_index) if card_index is not None else None
        ability_keys = entry.get("abilityKeys") or [] if entry else []
        ability_key = action.get("abilityKey")
        index = ability_keys.index(ability_key) if ability_key and ability_key in ability_keys else 0
        params[13] = (index if index >= 0 else 0) / 4
    if action_type == "resolve-choice" and choice_record is not None:
        direction = choice_record.get("direction")
        params[14] = 1.0 if direction == "forward" else (-1.0 if direction == "backward" else 0.0)
        if is_num(choice_record.get("steps")):
            params[15] = choice_record.get("steps") / 8
    if action_type == "use-badge":
        params[16] = action.get("badgeType", 0) / 4 if is_num(action.get("badgeType")) else 0.0
    pending = view.get("pendingChoice")
    if js_truthy(pending):
        options = pending.get("options") or {}
        if is_num(options.get("keep")):
            params[17] = options.get("keep") / 9
    if action_type == "transmute-batch":
        params[18] = len(action.get("elements") or []) / 4
    params[19] = 1.0 if paid_sources else 0.0
    params[20] = (
        vocab_index(NN_PENDING_KINDS, pending.get("kind")) / len(NN_PENDING_KINDS)
        if js_truthy(pending)
        else 0.0
    )
    params[21] = len(unique_uids) / 9
    params[22] = len(choice) / 9 if isinstance(choice, list) else 0.0
    params[23] = 1.0 if action_type == "resolve-choice" else 0.0
    return {
        "type": action_type,
        "typeIndex": vocab_index(NN_ACTION_TYPES, action_type),
        "cardRefs": card_refs,
        "params": params,
        "phi": list(phi[:16]),
    }


NN_ACTION_TYPES = (
    "draft-pick",
    "organize",
    "organize-all",
    "organize-reset",
    "use-badge",
    "draft-dice",
    "summon",
    "summon-otus",
    "activate",
    "transmute",
    "transmute-batch",
    "end-turn",
    "undo",
    "console-crystals",
    "console-energy",
    "console-gauge",
    "console-badges",
    "console-hand",
    "resolve-choice",
    "resign",
)


def encode_sample(sample: dict[str, Any], table: CardTable) -> dict[str, Any]:
    view = sample["view"]
    seat = sample["seat"]
    draft_info = sample.get("draftInfo")
    state = encode_state(view, seat, draft_info, table)
    actions = [
        encode_action(view, seat, candidate["action"], candidate.get("phi") or [], state, table)
        for candidate in sample.get("actions") or []
    ]
    return {"state": state, "actions": actions}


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
    table = CardTable(table_payload)
    results = [
        {"id": sample.get("id"), "sample": encode_sample(sample, table)}
        for sample in payload.get("samples") or []
    ]
    output = {"cardTableHash": table_payload.get("cardPoolHash"), "results": results}
    text = json.dumps(output, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
