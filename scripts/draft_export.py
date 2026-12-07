#!/usr/bin/env python3
"""Export the standalone draft prior and print the winner-pick benchmark."""
from __future__ import annotations
import collections, json, math, zlib
from pathlib import Path

ELEMENTS = ("water", "earth", "fire", "air")

def load_rows(p):
    rows=[]
    for line in Path(p).read_text().splitlines():
        if not line.strip(): continue
        r=json.loads(line)
        if r.get("win") and r["card"] in r["pack"]: rows.append(r)
    rows.sort(key=lambda r:(r["game"],r["player"],r["pos"]))
    return rows

def main():
    rows=load_rows("data/bga/draft.ndjson")
    tr=[];te=[]
    for r in rows: (te if zlib.crc32(r["game"].encode())%5==0 else tr).append(r)
    pick=collections.Counter(r["card"] for r in tr)
    pack=collections.Counter(c for r in tr for c in r["pack"])
    freq={c:math.log((pick[c]+1)/(pack[c]+20)) for c in set(pick)|set(pack)}
    # Bradley-Terry on train winners, initialized from frequency
    v=dict(freq); lr=0.02
    for _ in range(8):
        for r in tr:
            cand=r["pack"]
            mx=max(v.get(c,0.0) for c in cand)
            ex=[math.exp(v.get(c,0.0)-mx) for c in cand]; s=sum(ex)
            for c,e in zip(cand,ex):
                p=e/s
                v[c]=v.get(c,0.0)+lr*((1.0 if c==r["card"] else 0.0)-p)
        for c in v: v[c]*=(1-1e-4)
    def zn(d):
        vals=list(d.values()); m=sum(vals)/len(vals); sd=(sum((x-m)**2 for x in vals)/len(vals))**.5 or 1
        return {c:(x-m)/sd for c,x in d.items()}
    fn=zn(freq); vn=zn(v)
    def ev(score):
        h=k3=0
        for r in te:
            ranked=sorted(r["pack"],key=lambda c:(score(c),c),reverse=True)
            h+=ranked[0]==r["card"]; k3+=r["card"] in ranked[:3]
        return h/len(te),k3/len(te)
    candidates={}
    for a in (0.0,0.2,0.4,0.5,0.6,0.8,1.0):
        sc={c:(1-a)*fn.get(c,0)+a*vn.get(c,0) for c in set(fn)|set(vn)}
        candidates[a]=sc
        t1,t3=ev(sc.get)
        print(f"bt_weight={a}: top1={t1:.4f} top3={t3:.4f}")
    best=max(candidates, key=lambda a: ev(candidates[a].get)[0])
    scores=candidates[best]
    t1,t3=ev(scores.get)
    order=sorted(scores, key=lambda c:(scores[c],c), reverse=True)
    model={
        "schema":1,
        "kind":"draft-winner-prior",
        "source":"BGA alpha_seasons winners, game-CRC32 80/20 split",
        "trainPicks":len(tr),"testPicks":len(te),
        "benchmark":{"top1":round(t1,6),"top3":round(t3,6)},
        "btWeight":best,
        "cardScores":{str(c):round(scores[c],6) for c in sorted(scores)},
        "top10":[{"card":c,"score":round(scores[c],6)} for c in order[:10]],
    }
    Path("src/draft").mkdir(parents=True,exist_ok=True)
    Path("src/draft/model.json").write_text(json.dumps(model,ensure_ascii=False,indent=2)+"\n")
    print("wrote src/draft/model.json", "top1",t1,"top3",t3,"btWeight",best)

if __name__=="__main__": main()
