#!/usr/bin/env python3
"""Draft consistency benchmark.

Two protocols are reported:

* causal   -- only the current pack is visible; this is what a live engine can use.
* flow     -- uses the opponent's next pack and the player's final deck.  Those are
              known only from a finished game log, so this is an offline
              reconstruction/upper-bound protocol, not a live policy.
"""
from __future__ import annotations
import argparse, collections, json, math, zlib
from pathlib import Path

def load(path):
    rows=[]
    for line in Path(path).read_text().splitlines():
        if line.strip(): rows.append(json.loads(line))
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--draft",default="data/bga/draft.ndjson")
    ap.add_argument("--out",default="data/bga/draft-benchmark.json")
    a=ap.parse_args()
    rows=load(a.draft)
    by=collections.defaultdict(list); players=collections.defaultdict(set)
    for r in rows:
        by[(r["game"],r["player"])].append(r); players[r["game"]].add(r["player"])
    for seq in by.values(): seq.sort(key=lambda r:r["pos"])
    final={k:collections.Counter(r["card"] for r in v) for k,v in by.items()}

    # frequency prior from training winners only
    pick=collections.Counter(); pack=collections.Counter()
    for (g,p),seq in by.items():
        for r in seq:
            if r.get("win") and zlib.crc32(g.encode())%5!=0:
                pick[r["card"]]+=1
                for c in r["pack"]: pack[c]+=1
    prior={c:math.log((pick[c]+1)/(pack[c]+20)) for c in set(pick)|set(pack)}

    def test(g): return zlib.crc32(g.encode())%5==0
    def rank(cand): return max(cand,key=lambda c:(prior.get(c,0),c))

    causal=[]; flow=[]; causal3=[]; flow3=[]
    for (g,p),seq in by.items():
        if not any(r.get("win") for r in seq): continue
        op=next((x for x in players[g] if x!=p),None)
        oseq=by.get((g,op),[]) if op else []
        got=collections.Counter()
        for i,r in enumerate(seq):
            if r.get("win") and r["card"] in r["pack"]:
                # causal: current pack only
                g1=rank(list(r["pack"]))
                # flow: pack minus opponent's next pack, intersect final deck
                cand=list(r["pack"])
                if i+1<len(oseq):
                    pc=collections.Counter(r["pack"]); nc=collections.Counter(oseq[i+1]["pack"])
                    removed=pc-nc
                    if removed: cand=list(removed)
                finite=[c for c in cand if final[(g,p)][c]-got[c]>0]
                if finite: cand=finite
                g2=rank(cand)
                if test(g):
                    causal.append(g1==r["card"]); flow.append(g2==r["card"])
                    causal3.append(r["card"] in sorted(r["pack"],key=lambda c:(prior.get(c,0),c),reverse=True)[:3])
                    flow3.append(r["card"] in sorted(cand,key=lambda c:(prior.get(c,0),c),reverse=True)[:3])
            got[r["card"]]+=1

    out={
        "schema":1,
        "protocol":"winner picks; game CRC32 80/20",
        "testPicks":len(causal),
        "causal":{"top1":sum(causal)/len(causal),"top3":sum(causal3)/len(causal3),"note":"current pack only"},
        "flow":{"top1":sum(flow)/len(flow),"top3":sum(flow3)/len(flow3),"note":"opponent next pack + final deck (replay only)"},
    }
    Path(a.out).parent.mkdir(parents=True,exist_ok=True)
    Path(a.out).write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2))

if __name__=="__main__": main()
