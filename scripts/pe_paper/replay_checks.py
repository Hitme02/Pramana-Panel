import json, sys
from collections import Counter, defaultdict
import numpy as np
V2L = {"SUPPORT": "supported", "REFUTE": "contradicted", "MIXED": "mixed", "SILENT": "insufficient"}
def maj(pos):
    v = Counter(x["v"] for x in pos if x["v"] != "SILENT").most_common()
    if not v or (len(v) > 1 and v[0][1] == v[1][1]): return "insufficient", 0.5
    return V2L[v[0][0]], 0
data = json.load(open("logs.json"))
by = defaultdict(dict)
for r in data: by[(r["model"], r["dataset"], r["cond"])][r["item"]] = r
def r1(r): return sorted([x for x in r["positions"] if x["r"] == 1], key=lambda x: x["m"])
EVID=["scifact","averitec","iks"]
print("1) replay validity: subset of full pramana round-1 vs logged minus-X round-1 (qwen)")
for x in ["pratyaksa","anumana","upamana","sabda"]:
    same=tot=0; acc_sub=acc_log=0
    for d in EVID:
        full=by[("qwen2.5-14b-8k",d,"pramana")]; ab=by[("qwen2.5-14b-8k",d,f"pramana-minus-{x}")]
        for it,r in ab.items():
            a=[(p["m"],p["v"],p["c"]) for p in r1(r)]
            b=[(p["m"],p["v"],p["c"]) for p in r1(full[it]) if p["m"]!=x]
            same+= a==b; tot+=1
            acc_sub += maj([p for p in r1(full[it]) if p["m"]!=x])[0]==r["gold"]
            acc_log += maj(r1(r))[0]==r["gold"]
    print(f"  minus-{x:10} identical round-1 replies {same}/{tot}; R1-majority acc replayed {acc_sub/tot:.3f} vs logged run {acc_log/tot:.3f}")
print("\n2) majority-class baselines (always predict the most common gold label of the pooled set / per dataset)")
for m in ["qwen2.5-14b-8k","llama3.1-8b-8k"]:
    for d in EVID:
        g=[r["gold"] for r in by[(m,d,"pramana")].values()]
        c=Counter(g); print(f"  {m:15} {d:9} n={len(g)} gold mix {dict(c)}  majority-class acc {c.most_common(1)[0][1]/len(g):.3f}")
    g=[r["gold"] for d in EVID for r in by[(m,d,"pramana")].values()]
    c=Counter(g); print(f"  {m:15} pooled    majority-class acc {c.most_common(1)[0][1]/len(g):.3f}")
