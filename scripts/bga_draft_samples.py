#!/usr/bin/env python3
"""Build clean 2-player BGA draft samples for BC training.

The old ``data/bga/draft.ndjson`` trusted the last ``newCardChoice`` for the
pack.  That is wrong for the ninth pick (the pack is the opponent's leftover,
and the event is a ``nextchoice`` pick), and it produced empty/duplicated packs
when a choice snapshot was missing.  This script reconstructs every pack from
the draft flow instead:

* round 1: the player's first ``newCardChoice``;
* round r>1: the opponent's pack at r-1 minus the opponent's pick at r-1;
* round 9: same rule, which yields the single leftover card;
* the player's own ``newCardChoice`` snapshot is authoritative when its size
  matches the round and contains the chosen card; the flow is a fallback and
  a consistency check.

Only complete 2-player drafts (9 picks each) with all card types mapped to BGX
ids are emitted.  Every sample is validated before it is written.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import tarfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bga_import import bgx_id, find_game, packet_events  # noqa: E402

VALID_UIDS = set(range(1, 95))
DROP_EXAMPLES = []


def note_drop(reason, gid, player, round_no, pack=None, card=None):
    if len(DROP_EXAMPLES) >= 20:
        return
    DROP_EXAMPLES.append({
        "game": gid, "reason": reason, "player": player, "pos": round_no,
        "pack": [c["uid"] for c in pack] if pack else None,
        "chosen": card["uid"] if card else None,
    })


def card_of(obj):
    if not isinstance(obj, dict):
        return None
    cid = obj.get("id")
    ctype = obj.get("type")
    if cid is None or ctype is None:
        return None
    return {"id": str(cid), "type": str(ctype), "uid": bgx_id(ctype)}


def cards_of(args):
    cards = args.get("cards") if isinstance(args, dict) else None
    if not isinstance(cards, list):
        return None
    out = []
    for c in cards:
        got = card_of(c)
        if got is not None:
            out.append(got)
    return out


class DraftPlayer:
    __slots__ = ("pid", "seat", "picks", "pending_pack", "open", "deferred")

    def __init__(self, pid, seat):
        self.pid = pid
        self.seat = seat
        self.picks = []          # list of dict(round, card, pack)
        self.pending_pack = None  # list of card dicts from newCardChoice
        self.open = True
        self.deferred = []        # nextchoice cards waiting for opponent pick 8


def parse_draft(raw, gid, stats):
    got = find_game(raw)
    if not got:
        stats["no_logs"] += 1
        return None
    logs, players = got
    players = [p for p in players if isinstance(p, dict) and p.get("id") is not None]
    if len(players) != 2:
        stats["not_two_player"] += 1
        return None
    if len({str(p["id"]) for p in players}) != 2:
        stats["duplicate_player_id"] += 1
        return None

    seats = {str(p["id"]): i for i, p in enumerate(players)}
    by_id = {str(p["id"]): DraftPlayer(str(p["id"]), i) for i, p in enumerate(players)}
    first_pid = None
    scores = {}
    winner_name = None
    months = 0
    year = 0

    def other(player):
        return by_id[[pid for pid in by_id if pid != player.pid][0]]

    def pack_for(player, round_no):
        """Pack the player sees before pick ``round_no`` (1-based)."""
        if round_no == 1:
            src = player.pending_pack
            return list(src) if src is not None else None
        opp = other(player)
        if len(opp.picks) < round_no - 1:
            return None
        prev = opp.picks[round_no - 2]
        chosen = prev["card"]["id"]
        return [c for c in prev["pack"] if c["id"] != chosen]

    def accept(player, card, round_no, event_seq=None):
        if round_no > 9:
            stats["too_many_picks"] += 1
            return False
        pack = None
        # Prefer the exact snapshot the player saw this round.
        if player.pending_pack is not None and len(player.pending_pack) == 10 - round_no:
            if any(c["id"] == card["id"] for c in player.pending_pack):
                pack = list(player.pending_pack)
        if pack is None:
            pack = pack_for(player, round_no)
        if pack is None:
            stats["missing_pack"] += 1
            note_drop("missing_pack", gid, player.pid, round_no, None, card)
            return False
        ids = [c["id"] for c in pack]
        if card["id"] not in ids:
            # Effect picks (and stale snapshots) look like draft picks; a real
            # draft pick always names a card in the derived pack.
            stats["ignored_not_in_pack"] += 1
            return "ignored"
        if len(set(ids)) != len(ids):
            stats["duplicate_pack_ids"] += 1
            note_drop("duplicate_pack_ids", gid, player.pid, round_no, pack, card)
            return False
        uids = [c["uid"] for c in pack]
        if any(u is None or u not in VALID_UIDS for u in uids):
            stats["unmapped_pack_card"] += 1
            note_drop("unmapped_pack_card", gid, player.pid, round_no, pack, card)
            return False
        if len(set(uids)) != len(uids):
            stats["duplicate_pack_type"] += 1
        player.picks.append({
            "round": round_no,
            "card": card,
            "pack": pack,
            "uids": uids,
            "dupTypes": len(set(uids)) != len(uids),
            "seq": event_seq,
        })
        player.pending_pack = None
        return True

    def resolve_deferred(player):
        while player.deferred and len(player.picks) < 9:
            pending = player.deferred.pop(0)
            accept(player, pending["card"], len(player.picks) + 1, pending["seq"])

    seq = 0
    for packet in logs:
        if not isinstance(packet, dict):
            continue
        channel = str(packet.get("channel", ""))
        pid = channel.rsplit("/p", 1)[-1] if channel.startswith("/player/p") else None
        for event in packet_events(packet):
            seq += 1
            t = event.get("type")
            args = event.get("args")
            if not isinstance(args, dict):
                args = {}

            if pid is not None:
                player = by_id.get(pid)
                if player is None:
                    continue
                if t == "newCardChoice":
                    cards = cards_of(args)
                    if cards:
                        player.pending_pack = cards
                elif t == "removeFromChoice":
                    if player.pending_pack is not None:
                        gone = card_of(args.get("card")) or card_of(args)
                        if gone is not None:
                            player.pending_pack = [
                                c for c in player.pending_pack if c["id"] != gone["id"]
                            ]
                elif t == "placeMyInLibrarynew":
                    player.open = False
                elif t == "pickPowerCard":
                    card = card_of(args.get("card"))
                    if card is None or not player.open or len(player.picks) >= 9:
                        continue
                    loc = args.get("card", {}).get("location")
                    if loc == "nextchoice":
                        player.deferred.append({"card": card, "seq": seq})
                    elif loc == "choice" and args.get("fromChoice"):
                        accept(player, card, len(player.picks) + 1, seq)
                # Resolve a buffered ninth pick once the opponent has pick 8.
                for p in by_id.values():
                    if p.deferred and len(p.picks) < 9 and len(other(p).picks) >= 8:
                        resolve_deferred(p)
                continue

            if not channel.startswith("/table/"):
                continue
            if t == "firstPlayer" and first_pid is None:
                first_pid = str(args.get("player_id")) if args.get("player_id") else None
            elif t == "updateScores":
                s = args.get("scores")
                if isinstance(s, dict):
                    for k, v in s.items():
                        try:
                            scores[str(k)] = int(v)
                        except (TypeError, ValueError):
                            pass
            elif t == "simpleNode":
                log = str(event.get("log", ""))
                if "wins!" in log and args.get("player_name"):
                    winner_name = str(args["player_name"])
            elif t == "timeProgression":
                try:
                    months = max(months, int(args.get("month", 0)))
                    year = max(year, int(args.get("year", 0)))
                except (TypeError, ValueError):
                    pass

    # Flush deferred picks in a deterministic order.
    for p in by_id.values():
        resolve_deferred(p)

    for p in by_id.values():
        if len(p.picks) != 9:
            stats["incomplete_player"] += 1
            return None

    # Chain check: pack(r+1) must equal pack(r) of the opponent minus their pick.
    # A mismatch means a BGA effect changed a pack; the snapshot itself is still
    # authoritative, so keep the game and flag its rows instead of dropping it.
    flow_ok = True
    for p in by_id.values():
        opp = other(p)
        for r in range(2, 10):
            expected = [c["id"] for c in opp.picks[r - 2]["pack"]
                        if c["id"] != opp.picks[r - 2]["card"]["id"]]
            actual = [c["id"] for c in p.picks[r - 1]["pack"]]
            if expected != actual:
                stats["flow_mismatch"] += 1
                flow_ok = False

    out = []
    for p in by_id.values():
        pid = p.pid
        score = scores.get(pid)
        opp = other(p)
        opp_score = scores.get(opp.pid)
        win = winner_name == next((x.get("name") for x in players if str(x.get("id")) == pid), None)
        if winner_name is None and score is not None and opp_score is not None:
            win = score > opp_score
        owned = []
        for pick in p.picks:
            uid = pick["card"]["uid"]
            packet_uids = [c["uid"] for c in pick["pack"]]
            owned_before = list(owned)
            owned_dup = len(set(owned_before + [uid])) != len(owned_before) + 1
            overlap = bool(set(packet_uids) & set(owned_before))
            bgx_compatible = (not pick["dupTypes"]) and (not owned_dup) and (not overlap)
            out.append({
                "game": gid,
                "player": pid,
                "seat": p.seat,
                "first": pid == first_pid,
                "pos": pick["round"],
                "pack": packet_uids,
                "chosen": uid,
                "chosenBga": pick["card"]["type"],
                "owned": owned_before,
                "dupTypes": pick["dupTypes"],
                "ownedDup": owned_dup,
                "packOwnedOverlap": overlap,
                "bgxCompatible": bgx_compatible,
                "flowOk": flow_ok,
                "win": bool(win),
                "score": score,
                "oppScore": opp_score,
                "year": year,
                "months": months,
                "seq": pick.get("seq"),
            })
            owned.append(uid)
            if len(packet_uids) != 10 - pick["round"]:
                stats["bad_pack_size"] += 1
                note_drop("bad_pack_size", gid, pid, pick["round"], pick["pack"], pick["card"])
                return None
            if len(set(packet_uids)) != len(packet_uids):
                pass  # duplicate types are legal in BGA packs; flag them below
            if uid not in packet_uids:
                stats["chosen_not_in_pack_uids"] += 1
                return None
    return out


def validate_samples(samples):
    by_game = collections.Counter()
    for s in samples:
        if not (1 <= s["pos"] <= 9):
            raise ValueError(f"bad pos: {s}")
        if len(s["pack"]) != 10 - s["pos"]:
            raise ValueError(f"bad pack size: {s['game']} p{s['player']} pos{s['pos']}")
        if s["chosen"] not in s["pack"]:
            raise ValueError(f"chosen not in pack: {s['game']} p{s['player']} pos{s['pos']}")
        if len(s["owned"]) != s["pos"] - 1:
            raise ValueError(f"bad owned length: {s['game']} p{s['player']} pos{s['pos']}")
        if any(not (1 <= u <= 94) for u in s["pack"] + [s["chosen"]] + s["owned"]):
            raise ValueError(f"uid out of range: {s['game']} p{s['player']} pos{s['pos']}")
        if s["bgxCompatible"]:
            if len(set(s["owned"] + [s["chosen"]])) != s["pos"]:
                raise ValueError(f"duplicate owned in bgxCompatible: {s['game']} p{s['player']} pos{s['pos']}")
            if set(s["pack"]) & set(s["owned"]):
                raise ValueError(f"pack overlaps owned in bgxCompatible: {s['game']} p{s['player']} pos{s['pos']}")
        by_game[(s["game"], s["player"])] += 1
    for key, count in by_game.items():
        if count != 9:
            raise ValueError(f"incomplete player in output: {key} has {count}")


def iter_games(archive):
    with tarfile.open(archive, "r|bz2") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".json"):
                continue
            handle = tf.extractfile(member)
            if handle is None:
                continue
            gid = os.path.basename(member.name).removesuffix(".json")
            try:
                raw = json.load(handle)
            except (json.JSONDecodeError, UnicodeDecodeError):
                yield gid, None
                continue
            yield gid, raw


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", default="alpha_seasons.tar.bz2")
    ap.add_argument("--out", default="data/bga/draft_samples.ndjson")
    ap.add_argument("--summary", default="data/bga/draft_samples_summary.json")
    ap.add_argument("--strict-out", default="data/bga/draft_samples_strict.ndjson")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--progress", type=int, default=200)
    args = ap.parse_args(argv)

    stats = collections.Counter()
    pos_counts = collections.Counter()
    games_out = 0
    samples = []
    started = time.time()

    seen_gids = set()
    for n, (gid, raw) in enumerate(iter_games(args.archive), 1):
        stats["games"] += 1
        if gid in seen_gids:
            stats["duplicate_game"] += 1
            continue
        seen_gids.add(gid)
        if raw is None:
            stats["bad_json"] += 1
        else:
            got = parse_draft(raw, gid, stats)
            if got:
                games_out += 1
                samples.extend(got)
                for s in got:
                    pos_counts[s["pos"]] += 1
        if args.limit and games_out >= args.limit:
            break
        if args.progress and n % args.progress == 0:
            print(f"  [{n}] games={stats['games']} unique={len(seen_gids)} complete={games_out} "
                  f"samples={len(samples)} t={time.time()-started:.0f}s", file=sys.stderr)

    validate_samples(samples)
    strict = [s for s in samples if s["bgxCompatible"]]

    def write_ndjson(path, rows):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    write_ndjson(args.out, samples)
    if args.strict_out:
        write_ndjson(args.strict_out, strict)

    summary = {
        "source": "BGA alpha_seasons, 2-player games, reconstructed pack flow",
        "gamesTotal": stats["games"],
        "uniqueGames": len(seen_gids),
        "gamesComplete": games_out,
        "samples": len(samples),
        "playersComplete": len(samples) // 9 if samples else 0,
        "strictSamples": len(strict),
        "strictGames": len({s["game"] for s in strict}),
        "gamesWithDupTypes": len({s["game"] for s in samples if s["dupTypes"]}),
        "gamesWithOwnedDup": len({s["game"] for s in samples if s["ownedDup"]}),
        "gamesWithFlowMismatch": len({s["game"] for s in samples if not s["flowOk"]}),
        "byPos": {str(p): pos_counts[p] for p in range(1, 10)},
        "drops": {k: stats[k] for k in sorted(stats) if k != "games"},
        "seconds": round(time.time() - started, 1),
        "dropExamples": DROP_EXAMPLES,
    }
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if samples else 1


if __name__ == "__main__":
    raise SystemExit(main())
