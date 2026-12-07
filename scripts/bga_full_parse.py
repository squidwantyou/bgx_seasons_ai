#!/usr/bin/env python3
"""Parse one BGA Seasons game log into a complete, ordered timeline.

This is the reference implementation for docs/BGA_LOG_PARSING.md.  It keeps every
event (not only draft picks), applies the small amount of state tracking that is
useful for analysis (month/year/active player, scores, energy, gauge, reserve),
and can read either one already-extracted JSON or a member of the tar archive.

Examples:
  python3 scripts/bga_full_parse.py --file /tmp/671396076.json
  python3 scripts/bga_full_parse.py --archive alpha_seasons.tar.bz2 \
      --game-id 671396076 --out data/bga/full-671396076.json
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bga_import import bgx_id, card_types, find_game, packet_events  # noqa: E402


def sid(value):
    return None if value is None else str(value)


def parse_full(raw, fallback_id):
    got = find_game(raw)
    if not got:
        raise ValueError("no logs/players found")
    logs, players = got
    players = [p for p in players if isinstance(p, dict) and p.get("id") is not None]
    if len(players) != 2:
        raise ValueError("not a two-player game")

    by_id = {str(p["id"]): p for p in players}
    seat_of = {str(p["id"]): i for i, p in enumerate(players)}
    state = {
        "month": 0,
        "year": 0,
        "active": None,
        "scores": {},
        "scores_history": [],
        "event_counts": collections.Counter(),
        "player_counts": collections.Counter(),
        "draft": {pid: [] for pid in by_id},
        "draft_open": {pid: True for pid in by_id},
        "avail": {pid: [] for pid in by_id},
        "energy_gain": {pid: collections.Counter() for pid in by_id},
        "energy_discard": {pid: 0 for pid in by_id},
        "energy_on_card": {pid: 0 for pid in by_id},
        "gauge": {pid: 0 for pid in by_id},
        "reserve": {pid: None for pid in by_id},
        "summons": [],
        "activations": [],
        "card_points": {pid: 0 for pid in by_id},
        "transmute_points": {pid: 0 for pid in by_id},
        "dice": collections.Counter(),
        "final_breakdown": {pid: {} for pid in by_id},
        "winner": None,
        "first_player": None,
        "first_seat": None,
    }
    events = []
    seq = 0

    for packet in logs:
        if not isinstance(packet, dict):
            continue
        channel = str(packet.get("channel", ""))
        channel_player = None
        if channel.startswith("/player/p"):
            channel_player = channel.rsplit("/p", 1)[-1]
        is_table = channel.startswith("/table/")

        for event in packet_events(packet):
            t = event.get("type")
            args = event.get("args")
            if not isinstance(args, dict):
                args = {}
            seq += 1
            state["event_counts"][t] += 1
            if channel_player is not None:
                state["player_counts"][t] += 1

            # ---- public state updates -------------------------------------
            if t == "timeProgression":
                try:
                    state["month"] = max(state["month"], int(args.get("month", 0)))
                    state["year"] = max(state["year"], int(args.get("year", 0)))
                except (TypeError, ValueError):
                    pass
            elif t == "gameStateChange":
                if args.get("active_player") is not None:
                    state["active"] = sid(args["active_player"])
                reflex = args.get("reflexion")
                if isinstance(reflex, dict) and isinstance(reflex.get("total"), dict):
                    state["scores"].update({str(k): int(v) for k, v in reflex["total"].items()
                                            if str(v).lstrip("-").isdigit()})
            elif t == "updateScores":
                scores = args.get("scores")
                if isinstance(scores, dict):
                    clean = {}
                    for k, v in scores.items():
                        try:
                            clean[str(k)] = int(v)
                        except (TypeError, ValueError):
                            pass
                    if clean:
                        state["scores"].update(clean)
                        state["scores_history"].append(dict(clean))
            elif t == "firstPlayer":
                if state["first_player"] is None:
                    state["first_player"] = sid(args.get("player_id"))
                    state["first_seat"] = seat_of.get(state["first_player"])
            elif t == "simpleNode":
                log = str(event.get("log", ""))
                if "wins!" in log and args.get("player_name"):
                    state["winner"] = str(args["player_name"])
            elif t == "summon":
                card = args.get("card")
                bga_type = card.get("type") if isinstance(card, dict) else None
                pid = sid(args.get("player_id"))
                state["summons"].append({
                    "player": pid,
                    "card": bgx_id(bga_type),
                    "bgaType": bga_type,
                    "month": state["month"],
                })
            elif t == "active":
                card = args.get("card")
                bga_type = card.get("type") if isinstance(card, dict) else None
                pid = sid(args.get("player_id"))
                state["activations"].append({
                    "player": pid,
                    "card": bgx_id(bga_type),
                    "bgaType": bga_type,
                    "month": state["month"],
                })
            elif t == "chooseDie":
                state["dice"][str(args.get("die_type"))] += 1

            # ---- per-player resources / points ----------------------------
            pid = sid(args.get("player_id") or args.get("playerId"))
            if pid in by_id:
                if t == "gainEnergy":
                    et = str(args.get("energy_type", ""))
                    state["energy_gain"][pid][et] += 1
                elif t == "discardEnergy":
                    try:
                        state["energy_discard"][pid] += int(args.get("nbr", 0))
                    except (TypeError, ValueError):
                        pass
                elif t == "placeEnergyOnCard":
                    state["energy_on_card"][pid] += 1
                elif t == "incInvocationLevel":
                    try:
                        state["gauge"][pid] = max(state["gauge"][pid], int(args.get("new", 0)))
                    except (TypeError, ValueError):
                        pass
                elif t == "reserveSizeChange":
                    try:
                        state["reserve"][pid] = int(args.get("reserve_size", 0))
                    except (TypeError, ValueError):
                        pass
                elif t == "score":
                    try:
                        state["card_points"][pid] += int(args.get("points", 0))
                    except (TypeError, ValueError):
                        pass
                elif t == "winPoints":
                    try:
                        state["transmute_points"][pid] += int(args.get("points", 0))
                    except (TypeError, ValueError):
                        pass
                elif t in {"cristalsScore", "rawCardsScore", "eogCardsScore",
                           "scoreAdditionalActions", "tokenScore", "scoreAfterEnd"}:
                    state["final_breakdown"][pid][t] = args.get("points")

            # ---- draft ----------------------------------------------------
            if channel_player is not None:
                if t == "newCardChoice":
                    state["avail"][channel_player] = card_types(args)
                elif t == "placeMyInLibrarynew":
                    state["draft_open"][channel_player] = False
                elif t == "pickPowerCard":
                    card = args.get("card")
                    loc = card.get("location") if isinstance(card, dict) else None
                    is_pick = (args.get("fromChoice") and loc == "choice") or loc == "nextchoice"
                    if (is_pick and state["draft_open"].get(channel_player, False)
                            and len(state["draft"][channel_player]) < 9):
                        chosen = card.get("type")
                        state["draft"][channel_player].append({
                            "card": bgx_id(chosen),
                            "bgaType": chosen,
                            "pack": [bgx_id(x) for x in state["avail"][channel_player]],
                            "rawPack": list(state["avail"][channel_player]),
                        })

            events.append({
                "seq": seq,
                "channel": "player" if channel_player is not None else ("table" if is_table else "other"),
                "channelPlayer": channel_player,
                "type": t,
                "month": state["month"],
                "year": state["year"],
                "player": pid,
                "cardType": (args.get("card") or {}).get("type") if isinstance(args.get("card"), dict) else None,
                "cardId": (args.get("card") or {}).get("id") if isinstance(args.get("card"), dict) else None,
                "points": args.get("points"),
                "args": args,
            })

    if state["winner"] is None and state["scores"]:
        state["winner"] = max(state["scores"], key=lambda k: state["scores"][k])

    out_players = []
    for p in players:
        pid = str(p["id"])
        out_players.append({
            "id": pid,
            "name": p.get("name"),
            "seat": seat_of[pid],
            "score": state["scores"].get(pid),
            "winner": state["winner"] is not None and p.get("name") == state["winner"],
            "draft": state["draft"].get(pid, []),
            "draftComplete": len(state["draft"].get(pid, [])) == 9,
            "summons": [x for x in state["summons"] if x["player"] == pid],
            "activations": [x for x in state["activations"] if x["player"] == pid],
            "energyGain": dict(state["energy_gain"][pid]),
            "energyDiscard": state["energy_discard"][pid],
            "energyOnCard": state["energy_on_card"][pid],
            "gaugeMax": state["gauge"][pid],
            "reserveSize": state["reserve"][pid],
            "cardPoints": state["card_points"][pid],
            "transmutePoints": state["transmute_points"][pid],
            "finalBreakdown": state["final_breakdown"][pid],
        })

    return {
        "game": fallback_id,
        "players": out_players,
        "winner": state["winner"],
        "firstPlayer": state["first_player"],
        "firstSeat": state["first_seat"],
        "months": state["month"],
        "year": state["year"],
        "scores": state["scores"],
        "eventCounts": dict(state["event_counts"]),
        "playerEventCounts": dict(state["player_counts"]),
        "dice": dict(state["dice"]),
        "events": events,
    }


def iter_archive_member(archive, game_id):
    with tarfile.open(archive, "r|bz2") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".json"):
                continue
            if game_id and not os.path.basename(m.name).startswith(game_id):
                continue
            f = tf.extractfile(m)
            if f is not None:
                yield m.name, f


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="already-extracted JSON")
    ap.add_argument("--archive", default="alpha_seasons.tar.bz2")
    ap.add_argument("--game-id", help="e.g. 671396076")
    ap.add_argument("--out", help="write JSON here; default stdout")
    ap.add_argument("--no-events", action="store_true", help="omit the full event list")
    args = ap.parse_args(argv)

    if args.file:
        raw = json.load(open(args.file, encoding="utf-8"))
        result = parse_full(raw, os.path.basename(args.file).removesuffix(".json"))
    else:
        if not args.game_id:
            print("--game-id is required with --archive", file=sys.stderr)
            return 2
        found = None
        for name, f in iter_archive_member(args.archive, args.game_id):
            found = (name, json.load(f))
            break
        if found is None:
            print("game not found", file=sys.stderr)
            return 1
        result = parse_full(found[1], os.path.basename(found[0]).removesuffix(".json"))

    if args.no_events:
        result.pop("events", None)
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        open(args.out, "w", encoding="utf-8").write(text + "\n")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
