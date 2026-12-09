#!/usr/bin/env python3
"""Translate BGA Seasons logs into BGX-shaped action records.

The two implementations do not share a state model, so this adapter is
deliberately conservative: it emits a BGX action only when the BGA event carries
enough information to name that action.  It does **not** try to replay the game
inside the BGX engine, and it never invents payment sources, ability keys or
badge elements that BGA did not record.

Exact mappings
--------------
``pickPowerCard`` (draft) -> ``{"type":"draft-pick","cardUid":N}``
    The visible pack is reconstructed by ``bga_draft_samples.parse_draft`` and
    attached as context.  This is the pack -> choice mapping the trainer needs.
``chooseDie`` -> ``{"type":"draft-dice","dieIndex":i}``
    BGA names the die by id (``newDices`` gives the current pool); BGX uses a
    zero-based index into the same pool.
``bonusUsed`` with ``bonus_id`` 2 or 3 -> ``use-badge`` 2/3
    Those badges have no additional fields in BGX.

Partial mappings
----------------
``summon`` / ``fromOtus`` -> ``summon`` / ``summon-otus`` (card only; payment
omitted), ``active`` -> ``activate`` (card only; ability key omitted),
``bonusUsed`` 1 and 4 -> ``use-badge`` with missing element/die fields.

Everything else is counted as unmapped and dropped.  In particular, BGA effect
picks, library picks, transmute bookkeeping and implicit end-of-turn are not
BGX actions and are not guessed.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bga_import import bgx_id, find_game, packet_events  # noqa: E402
from bga_draft_samples import iter_games, parse_draft  # noqa: E402
from bga_full_parse import parse_full  # noqa: E402

VALID_UIDS = set(range(1, 95))
BADGE_TYPES = {1, 2, 3, 4}

# BGA events that represent a player decision but have no reliable BGX shape.
UNMAPPED_DECISIONS = (
    "keepPowerCard",
    "pickLibraryCards",
    "placeMyInLibrarynew",
    "discardFromTableau",
    "ravenCopy",
    "replaceOrb",
    "rerollDice",
    "removeFromChoice",
    "cursedTreatise",
)


def event_stream(raw):
    """Yield ``(seq, channel, pid, event)`` in log order."""
    got = find_game(raw)
    if not got:
        return
    logs, _players = got
    seq = 0
    for packet in logs:
        if not isinstance(packet, dict):
            continue
        channel = str(packet.get("channel", ""))
        pid = channel.rsplit("/p", 1)[-1] if channel.startswith("/player/p") else None
        for event in packet_events(packet):
            seq += 1
            yield seq, channel, pid, event


def _card_uid(obj):
    card = obj.get("card") if isinstance(obj, dict) else None
    if not isinstance(card, dict):
        return None
    return bgx_id(card.get("type"))


def draft_seq_map(raw, rows):
    """Match reconstructed draft rows to their original pick events."""
    by_player = collections.defaultdict(list)
    for row in rows:
        by_player[row["player"]].append(row)
    for value in by_player.values():
        value.sort(key=lambda r: r["pos"])

    used = collections.Counter()
    out = {}
    for seq, _channel, pid, event in event_stream(raw):
        if pid is None or event.get("type") != "pickPowerCard":
            continue
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        card = args.get("card")
        if not isinstance(card, dict):
            continue
        loc = card.get("location")
        is_draft = (loc == "choice" and args.get("fromChoice")) or loc == "nextchoice"
        if not is_draft:
            continue
        uid = bgx_id(card.get("type"))
        pending = by_player.get(pid, [])
        i = used[pid]
        if i < len(pending) and pending[i]["chosen"] == uid:
            out[(pid, pending[i]["pos"])] = seq
            used[pid] += 1
    return out


def draft_records(rows, raw, gid):
    # New parses carry the exact pick event seq; the fallback keeps older rows
    # (and hand-written fixtures) working.
    seqs = draft_seq_map(raw, rows) if any(r.get("seq") is None for r in rows) else {}
    rows = sorted(rows, key=lambda r: (r["pos"], r["seat"]))
    records = []
    for row in rows:
        records.append({
            "game": gid,
            "seq": row.get("seq") if row.get("seq") is not None
            else seqs.get((row["player"], row["pos"])),
            "phase": "draft",
            "player": row["player"],
            "seat": row["seat"],
            "pos": row["pos"],
            "action": {"type": "draft-pick", "cardUid": row["chosen"]},
            "context": {
                "pack": row["pack"],
                "chosenBga": row["chosenBga"],
                "owned": row["owned"],
                "bgxCompatible": row["bgxCompatible"],
                "flowOk": row["flowOk"],
            },
            "confidence": "exact",
            "missing": [],
        })
    return records


def map_choose_die(args, dice_ids):
    die = args.get("die")
    if die is None or not dice_ids:
        return None, "die_not_found"
    die = str(die)
    try:
        index = dice_ids.index(die)
    except ValueError:
        return None, "die_not_found"
    return {
        "action": {"type": "draft-dice", "dieIndex": index},
        "context": {"dieId": die, "dieType": args.get("die_type"), "dice": list(dice_ids)},
        # The BGA die id is exact; the zero-based index assumes the BGX dice
        # array is in the same order, which the adapter cannot verify without
        # the BGX state.
        "confidence": "partial",
        "missing": ["bgxDiceOrder"],
    }, None


def map_bonus(args):
    try:
        badge = int(args.get("bonus_id"))
    except (TypeError, ValueError):
        return None, "unknown_bonus"
    if badge not in BADGE_TYPES:
        return None, "unknown_bonus"
    action = {"type": "use-badge", "badgeType": badge}
    context = {"bonusName": args.get("bonus_name")}
    if badge == 1:
        return {"action": action, "context": context, "confidence": "partial",
                "missing": ["fromElements", "toElements"]}, None
    if badge == 4:
        return {"action": action, "context": context, "confidence": "partial",
                "missing": ["dieId"]}, None
    return {"action": action, "context": context, "confidence": "exact", "missing": []}, None


def map_summon(args):
    uid = _card_uid(args)
    if uid is None or uid not in VALID_UIDS:
        return None, "unmapped_card"
    action_type = "summon-otus" if args.get("fromOtus") else "summon"
    return {
        "action": {"type": action_type, "cardUid": uid},
        "context": {"bgaType": (args.get("card") or {}).get("type")},
        "confidence": "partial",
        "missing": ["paidElements", "paidSources"],
    }, None


def map_activate(args):
    uid = _card_uid(args)
    if uid is None or uid not in VALID_UIDS:
        return None, "unmapped_card"
    return {
        "action": {"type": "activate", "cardUid": uid},
        "context": {"bgaType": (args.get("card") or {}).get("type")},
        "confidence": "partial",
        "missing": ["abilityKey", "paidSources"],
    }, None


def play_records(raw, gid, seat_of, draft_seqs=None):
    """Map non-draft events; returns (records, stats)."""
    stats = collections.Counter()
    dice_ids = []
    records = []
    try:
        full = parse_full(raw, gid)
    except (ValueError, KeyError, TypeError):
        stats["full_parse_failed"] += 1
        return records, stats

    for event in full["events"]:
        t = event.get("type")
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        seq = event.get("seq")
        pid = event.get("player") or args.get("player_id")
        pid = str(pid) if pid is not None else None

        if t == "newDices":
            dices = args.get("dices")
            if isinstance(dices, list):
                dice_ids = [str(d.get("id")) for d in dices if isinstance(d, dict)]
            continue

        mapped = None
        reason = None
        if t == "chooseDie" and pid is not None:
            mapped, reason = map_choose_die(args, dice_ids)
        elif t == "summon" and pid is not None:
            mapped, reason = map_summon(args)
        elif t == "active" and pid is not None:
            mapped, reason = map_activate(args)
        elif t == "bonusUsed" and pid is not None:
            mapped, reason = map_bonus(args)
        elif t == "pickPowerCard":
            # A draft pick was already emitted by parse_draft; every other
            # pickPowerCard is a card-effect choice with no BGX equivalent.
            if seq not in (draft_seqs or set()):
                stats["dropped_effect_pick"] += 1
            continue
        elif t in UNMAPPED_DECISIONS:
            stats[f"dropped_{t}"] += 1
            continue
        else:
            continue

        if mapped is None:
            stats[reason or "unmapped"] += 1
            continue
        records.append({
            "game": gid,
            "seq": seq,
            "phase": "play",
            "player": pid,
            "seat": seat_of.get(pid),
            "pos": None,
            "action": mapped["action"],
            "context": mapped["context"],
            "confidence": mapped["confidence"],
            "missing": mapped["missing"],
            "month": event.get("month"),
            "year": event.get("year"),
        })
        stats["mapped_" + mapped["action"]["type"]] += 1
    return records, stats


def adapt_game(raw, gid):
    """Return (records, stats) for one BGA game."""
    stats = collections.Counter()
    got = find_game(raw)
    if not got:
        stats["no_logs"] += 1
        return [], stats
    _logs, players = got
    players = [p for p in players if isinstance(p, dict) and p.get("id") is not None]
    seat_of = {str(p["id"]): i for i, p in enumerate(players)}

    rows = parse_draft(raw, gid, stats)
    records = []
    draft_seqs = set()
    if rows:
        draft = draft_records(rows, raw, gid)
        records.extend(draft)
        draft_seqs = {r["seq"] for r in draft if r["seq"] is not None}
        stats["draft_games"] += 1
        stats["draft_actions"] += len(rows)
    play, play_stats = play_records(raw, gid, seat_of, draft_seqs)
    records.extend(play)
    stats.update(play_stats)

    if records:
        stats["games"] += 1
    records.sort(key=lambda r: (r["seq"] is None, r["seq"] or 0, r["phase"] != "draft"))
    return records, stats


def validate(records):
    for r in records:
        action = r["action"]
        if action["type"] == "draft-pick":
            uid = action["cardUid"]
            pack = r["context"]["pack"]
            if not (1 <= uid <= 94):
                raise ValueError(f"bad draft uid: {r}")
            if len(pack) != 10 - r["pos"]:
                raise ValueError(f"bad pack size in action: {r}")
            if uid not in pack:
                raise ValueError(f"draft uid not in pack: {r}")
        elif action["type"] == "draft-dice":
            if not (0 <= action["dieIndex"] < 8):
                raise ValueError(f"bad dieIndex: {r}")
        elif action["type"] in ("summon", "summon-otus", "activate"):
            if not (1 <= action["cardUid"] <= 94):
                raise ValueError(f"bad card uid in action: {r}")
        elif action["type"] == "use-badge":
            if action["badgeType"] not in BADGE_TYPES:
                raise ValueError(f"bad badgeType: {r}")
        else:
            raise ValueError(f"unknown action type: {r}")


def write_ndjson(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--archive", default="alpha_seasons.tar.bz2")
    ap.add_argument("--file", help="single extracted JSON")
    ap.add_argument("--game-id", help="single game id in the archive")
    ap.add_argument("--out", default="data/bga/actions.ndjson")
    ap.add_argument("--summary", default="data/bga/actions_summary.json")
    ap.add_argument("--limit", type=int, default=0, help="max complete games")
    ap.add_argument("--progress", type=int, default=200)
    ap.add_argument("--exact-only", action="store_true", help="drop partial mappings")
    ap.add_argument("--stdout", action="store_true", help="print records instead of files")
    args = ap.parse_args(argv)

    started = time.time()
    stats = collections.Counter()
    records = []

    if args.file:
        gid = os.path.basename(args.file).removesuffix(".json")
        with open(args.file, encoding="utf-8") as f:
            raw = json.load(f)
        got, one = adapt_game(raw, gid)
        records.extend(got)
        stats.update(one)
    elif args.game_id:
        from bga_full_parse import iter_archive_member
        raw = None
        for _name, handle in iter_archive_member(args.archive, args.game_id):
            raw = json.load(handle)
            break
        if raw is None:
            print(f"game {args.game_id} not found", file=sys.stderr)
            return 1
        got, one = adapt_game(raw, args.game_id)
        records.extend(got)
        stats.update(one)
    else:
        seen = set()
        games = 0
        for n, (gid, raw) in enumerate(iter_games(args.archive), 1):
            stats["json_files"] += 1
            if gid in seen:
                stats["duplicate_game"] += 1
                continue
            seen.add(gid)
            if raw is None:
                stats["bad_json"] += 1
                continue
            got, one = adapt_game(raw, gid)
            stats.update(one)
            if got:
                games += 1
                records.extend(got)
            if args.limit and games >= args.limit:
                break
            if args.progress and n % args.progress == 0:
                print(f"  [{n}] games={games} actions={len(records)} t={time.time()-started:.0f}s",
                      file=sys.stderr)

    if args.exact_only:
        before = len(records)
        records = [r for r in records if r["confidence"] == "exact"]
        stats["dropped_partial"] += before - len(records)

    validate(records)
    for r in records:
        stats["action_" + r["action"]["type"]] += 1
        stats["confidence_" + r["confidence"]] += 1

    summary = {
        "source": "BGA alpha_seasons 2p -> BGX-shaped actions; no replay guarantee",
        "actionTypes": dict(sorted((k[7:], v) for k, v in stats.items()
                                   if k.startswith("action_"))),
        "confidence": dict(sorted((k[11:], v) for k, v in stats.items()
                                  if k.startswith("confidence_"))),
        "draftGames": stats["draft_games"],
        "draftActions": stats["draft_actions"],
        "records": len(records),
        "gamesWithActions": len({r["game"] for r in records}),
        "seconds": round(time.time() - started, 1),
        "stats": dict(sorted(stats.items())),
    }

    if args.stdout:
        print(json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=1))
        return 0

    write_ndjson(args.out, records)
    os.makedirs(os.path.dirname(os.path.abspath(args.summary)), exist_ok=True)
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if records else 1


if __name__ == "__main__":
    raise SystemExit(main())
