#!/usr/bin/env python3
"""Stream BoardGameArena Seasons logs into compact, BGX-mapped records.

The tar archive is never extracted. Only a small NDJSON summary and one line per
draft pick are written, so a 5 GiB archive costs tens of MiB on disk.

BGA card type ids are grouped, not the same as BGX printed ids:
  1..50   -> 1..50
  101..120 -> 51..70
  201..221 -> 71..91
  222     -> 222 (Replica)
  301..303 -> 94, 93, 92 (Speedwall, Orb of Ragfield, Crystal Titan)
This was checked name-by-name against the BGA card list and the BGX card table.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import tarfile
import time

BGX_MAX = 95
MAX_SEATS = 2


def bgx_id(bga_type):
    try:
        t = int(bga_type)
    except (TypeError, ValueError):
        return None
    if 1 <= t <= 50:
        return t
    if 101 <= t <= 120:
        return t - 50
    if 201 <= t <= 221:
        return t - 130
    if t == 222:
        return 222
    if 301 <= t <= 303:
        return 395 - t
    return None


def find_game(raw):
    """Return (logs, players) for the two known BGA export shapes."""
    seen = set()

    def walk(obj, depth=0):
        if depth > 6 or id(obj) in seen:
            return None
        seen.add(id(obj))
        if isinstance(obj, dict):
            logs, players = obj.get("logs"), obj.get("players")
            if isinstance(logs, list) and isinstance(players, list) and players:
                return logs, players
            for v in obj.values():
                got = walk(v, depth + 1)
                if got:
                    return got
        elif isinstance(obj, list):
            for v in obj:
                got = walk(v, depth + 1)
                if got:
                    return got
        return None

    return walk(raw)


def packet_events(packet):
    data = packet.get("data")
    if isinstance(data, list):
        for event in data:
            if isinstance(event, dict):
                yield event
    elif isinstance(data, dict):
        yield data


def card_types(args):
    cards = args.get("cards") if isinstance(args, dict) else None
    if not isinstance(cards, list):
        return []
    out = []
    for c in cards:
        if isinstance(c, dict):
            out.append(c.get("type"))
    return out


def parse_game(raw, fallback_id):
    got = find_game(raw)
    if not got:
        raise ValueError("no logs/players found")
    logs, players = got
    players = [p for p in players if isinstance(p, dict)]
    if len(players) != 2:
        raise ValueError("not a two-player game")
    by_id = {str(p.get("id")): p for p in players}
    seat_of = {str(p.get("id")): i for i, p in enumerate(players)}

    scores = {}
    winner = None
    first_player = None
    months = 0
    year = 0
    summons = []
    activates = []
    dice = collections.Counter()
    energies = []
    scores_history = []
    player_events = collections.Counter()
    table_events = collections.Counter()

    draft = {str(p.get("id")): [] for p in players}
    avail = {str(p.get("id")): [] for p in players}
    draft_open = {str(p.get("id")): True for p in players}

    for packet in logs:
        if not isinstance(packet, dict):
            continue
        channel = str(packet.get("channel", ""))
        pid = None
        if channel.startswith("/player/p"):
            pid = channel.rsplit("/p", 1)[-1]
        for event in packet_events(packet):
            t = event.get("type")
            args = event.get("args")
            if not isinstance(args, dict):
                args = {}
            if pid is not None:
                player_events[t] += 1
                if t == "newCardChoice":
                    avail[pid] = card_types(args)
                elif t == "placeMyInLibrarynew":
                    draft_open[pid] = False
                elif t == "pickPowerCard":
                    card = args.get("card")
                    loc = card.get("location") if isinstance(card, dict) else None
                    if (
                        isinstance(card, dict)
                        and draft_open.get(pid, False)
                        and len(draft.get(pid, [])) < 9
                        and (args.get("fromChoice") and loc == "choice" or loc == "nextchoice")
                    ):
                        chosen = card.get("type")
                        pack = list(avail.get(pid, []))
                        draft[pid].append(
                            {
                                "card": bgx_id(chosen),
                                "bgaType": chosen,
                                "pack": [bgx_id(x) for x in pack],
                                "rawPack": pack,
                            }
                        )
                continue

            if not channel.startswith("/table/"):
                continue
            table_events[t] += 1
            if t == "updateScores":
                s = args.get("scores")
                if isinstance(s, dict):
                    try:
                        cur = {str(k): int(v) for k, v in s.items()}
                        scores.update(cur)
                        scores_history.append(cur)
                    except (TypeError, ValueError):
                        pass
            elif t == "simpleNode":
                log = str(event.get("log", ""))
                if "wins" in log or "wins!" in log:
                    winner = args.get("player_name")
            elif t == "firstPlayer":
                if first_player is None:
                    first_player = args.get("player_id")
            elif t == "timeProgression":
                try:
                    months = max(months, int(args.get("month", 0)))
                except (TypeError, ValueError):
                    pass
                try:
                    year = max(year, int(args.get("year", 0)))
                except (TypeError, ValueError):
                    pass
            elif t == "summon":
                card_type = None
                card = args.get("card")
                if isinstance(card, dict):
                    card_type = card.get("type")
                if card_type is not None:
                    summons.append(
                        {
                            "player": str(args.get("player_id")),
                            "card": bgx_id(card_type),
                            "bgaType": card_type,
                            "month": months,
                        }
                    )
            elif t == "active":
                card = args.get("card")
                card_type = card.get("type") if isinstance(card, dict) else None
                if card_type is not None:
                    activates.append(
                        {
                            "player": str(args.get("player_id")),
                            "card": bgx_id(card_type),
                            "bgaType": card_type,
                            "month": months,
                        }
                    )
            elif t == "chooseDie":
                dice[str(args.get("die_type"))] += 1
            elif t == "discardEnergy":
                try:
                    energies.append(int(args.get("nbr", 0)))
                except (TypeError, ValueError):
                    pass

    if winner is None and scores:
        winner = max(scores, key=lambda k: scores[k])
    out_players = []
    for p in players:
        pid = str(p.get("id"))
        out_players.append(
            {
                "id": pid,
                "name": p.get("name"),
                "seat": seat_of[pid],
                "score": scores.get(pid),
                "winner": winner is not None and p.get("name") == winner,
                "picks": [x["card"] for x in draft.get(pid, [])],
                "picksBga": [x["bgaType"] for x in draft.get(pid, [])],
                "draftComplete": len(draft.get(pid, [])) == 9,
            }
        )
    first_seat = seat_of.get(str(first_player)) if first_player is not None else None
    return {
        "game": fallback_id,
        "players": out_players,
        "winner": winner,
        "firstPlayer": str(first_player) if first_player is not None else None,
        "firstSeat": first_seat,
        "months": months,
        "year": year,
        "scores": scores,
        "summons": summons,
        "activates": activates,
        "dice": dict(dice),
        "discardEnergy": energies,
        "draft": {pid: draft.get(pid, []) for pid in draft},
        "tableEvents": dict(table_events),
        "playerEvents": dict(player_events),
    }


def iter_json_members(archive, game_log_only=True):
    with tarfile.open(archive, "r|bz2") as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".json"):
                continue
            if game_log_only and "/game_log/" not in m.name:
                continue
            f = tf.extractfile(m)
            if f is None:
                continue
            yield m.name, f


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="alpha_seasons.tar.bz2")
    ap.add_argument("--out-dir", default="data/bga")
    ap.add_argument("--limit", type=int, default=0, help="parse at most N logs")
    ap.add_argument("--file", help="parse one JSON file and print summary")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.file:
        raw = json.load(open(args.file))
        print(json.dumps(parse_game(raw, os.path.basename(args.file)), ensure_ascii=False, indent=1))
        return 0

    if not os.path.exists(args.archive):
        print(f"missing archive: {args.archive}", file=sys.stderr)
        return 2
    os.makedirs(args.out_dir, exist_ok=True)
    games_path = os.path.join(args.out_dir, "games.ndjson")
    picks_path = os.path.join(args.out_dir, "draft.ndjson")
    summary_path = os.path.join(args.out_dir, "summary.json")

    started = time.time()
    total = 0
    failed = 0
    pick_rows = 0
    card_pick = collections.Counter()
    card_win = collections.Counter()
    card_draft = collections.Counter()
    bga_unmapped = collections.Counter()
    players = set()
    lengths = []
    scores = []
    first_wins = 0
    first_games = 0
    failures = []

    with open(games_path, "w", encoding="utf-8") as gf, open(picks_path, "w", encoding="utf-8") as pf:
        for name, f in iter_json_members(args.archive):
            total += 1
            try:
                raw = json.load(f)
                gid = os.path.basename(name)[:-5]
                rec = parse_game(raw, gid)
            except Exception as exc:  # noqa: BLE001 - data quality logging
                failed += 1
                if len(failures) < 20:
                    failures.append({"path": name, "error": str(exc)})
                if not args.quiet and failed % 50 == 0:
                    print(f"failed {failed}/{total}: {name}: {exc}", file=sys.stderr)
                if args.limit and total >= args.limit:
                    break
                continue

            rec["path"] = name
            gf.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            lengths.append(rec["months"])
            if rec["firstSeat"] is not None:
                first_games += 1
            for p in rec["players"]:
                players.add(p["id"])
                if p["score"] is not None:
                    scores.append(p["score"])
                if rec["firstSeat"] is not None and p["seat"] == rec["firstSeat"] and p["winner"]:
                    first_wins += 1
                for pos, pick in enumerate(rec["draft"].get(p["id"], []), 1):
                    c = pick["card"]
                    if c is None:
                        bga_unmapped[str(pick["bgaType"])] += 1
                        continue
                    card_draft[c] += 1
                    card_pick[(c, pos)] += 1
                    if p["winner"]:
                        card_win[c] += 1
                    pf.write(
                        json.dumps(
                            {
                                "game": rec["game"],
                                "player": p["id"],
                                "seat": p["seat"],
                                "pos": pos,
                                "card": c,
                                "pack": pick["pack"],
                                "win": p["winner"],
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    pick_rows += 1
            if args.limit and total >= args.limit:
                break
            if not args.quiet and total % 500 == 0:
                print(
                    f"{total} logs, {failed} failed, {pick_rows} picks, "
                    f"{time.time()-started:.1f}s",
                    file=sys.stderr,
                )

    summary = {
        "archive": args.archive,
        "logsSeen": total,
        "games": total - failed,
        "failed": failed,
        "failures": failures,
        "elapsedSec": round(time.time() - started, 1),
        "players": len(players),
        "draftPicks": pick_rows,
        "avgMonths": round(sum(lengths) / len(lengths), 2) if lengths else None,
        "avgScore": round(sum(scores) / len(scores), 2) if scores else None,
        "firstPlayerGames": first_games,
        "firstPlayerWinRate": round(first_wins / first_games, 4) if first_games else None,
        "unmappedBgaTypes": bga_unmapped.most_common(20),
        "topDrafted": card_draft.most_common(30),
        "topWinRates": [
            [c, card_draft[c], card_win[c], round(card_win[c] / card_draft[c], 3)]
            for c, _ in card_draft.most_common()
            if card_draft[c] >= 20
        ][:30],
        "outputs": {"games": games_path, "draft": picks_path, "summary": summary_path},
    }
    with open(summary_path, "w", encoding="utf-8") as sf:
        json.dump(summary, sf, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("topDrafted", "topWinRates")}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
