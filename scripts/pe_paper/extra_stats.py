"""Paper statistics on the logged runs (no model calls): Holm family, role-ranking interaction,
where the moderator wins and loses, and calls per item.

    cd results/pe_paper && uv run --with numpy --with scipy python ../../scripts/pe_paper/extra_stats.py logs.json first100
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest

V2L = {"SUPPORT": "supported", "REFUTE": "contradicted", "MIXED": "mixed", "SILENT": "insufficient"}
PANELS = ["pramana", "expertise", "expertise-indep", "generic"]
WINDOW = sys.argv[2] if len(sys.argv) > 2 else "first100"
EVID = ["scifact", "averitec", "iks"] if WINDOW == "first100" else ["scifact", "averitec"]
rng = np.random.default_rng(1)

by = defaultdict(dict)
for r in json.load(open(sys.argv[1])):
    ok = (WINDOW == "first100") if r["dataset"] == "iks" else (
        r["idx"] < 100 if WINDOW == "first100" else 100 <= r["idx"] < 170)
    if ok:
        by[(r["model"], r["dataset"], r["cond"])][r["item"]] = r
MODELS = [m for m in ["qwen2.5-14b-8k", "llama3.1-8b-8k"] if any(k[0] == m for k in by)]


def r1(r):
    return [x for x in r["positions"] if x["r"] == 1]


def vote(pos):
    v = Counter(x["v"] for x in pos if x["v"] != "SILENT").most_common()
    if not v or (len(v) > 1 and v[0][1] == v[1][1]):
        return "insufficient"
    return V2L[v[0][0]]


def rows(model, panel):
    return [r for d in EVID for r in by[(model, d, panel)].values()]


def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    return n01, n10, (binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


print(f"window {WINDOW}, datasets {EVID}\n")
print("1) Vote minus LLM moderator, McNemar exact, Holm over the 8 model x panel tests")
tests = []
for m in MODELS:
    for pnl in PANELS:
        rs = rows(m, pnl)
        j = [r["label"] == r["gold"] for r in rs]
        v = [vote(r1(r)) == r["gold"] for r in rs]
        n01, n10, p = mcnemar(j, v)  # n01: vote right, moderator wrong
        tests.append((m, pnl, len(rs), np.mean(j), np.mean(v), n01, n10, p))
adj = holm(np.array([t[-1] for t in tests]))
for t, a in zip(tests, adj):
    m, pnl, n, j, v, n01, n10, p = t
    print(f"  {m:15} {pnl:16} n={n} moderator {j:.3f} vote {v:.3f} diff {100*(v-j):+5.1f}  "
          f"vote-only {n01:3d} moderator-only {n10:3d}  p={p:.2g} Holm={a:.2g}")

print("\n2) Does the role-family gap depend on the decision rule? (pramana minus generic, bootstrap 95% CI)")
for m in MODELS:
    P, G = rows(m, "pramana"), rows(m, "generic")
    gi = {r["item"]: r for r in G}
    pairs = [(r, gi[r["item"]]) for r in P if r["item"] in gi]
    jp = np.array([a["label"] == a["gold"] for a, _ in pairs], float)
    jg = np.array([b["label"] == b["gold"] for _, b in pairs], float)
    vp = np.array([vote(r1(a)) == a["gold"] for a, _ in pairs], float)
    vg = np.array([vote(r1(b)) == b["gold"] for _, b in pairs], float)
    idx = rng.integers(0, len(pairs), (10000, len(pairs)))
    dj = (jp - jg)[idx].mean(1)
    dv = (vp - vg)[idx].mean(1)
    dd = dj - dv
    q = lambda x: (100 * np.percentile(x, 2.5), 100 * np.percentile(x, 97.5))
    print(f"  {m}: gap under moderator {100*(jp-jg).mean():+.1f} [{q(dj)[0]:+.1f},{q(dj)[1]:+.1f}]; "
          f"under vote {100*(vp-vg).mean():+.1f} [{q(dv)[0]:+.1f},{q(dv)[1]:+.1f}]; "
          f"difference {100*((jp-jg)-(vp-vg)).mean():+.1f} [{q(dd)[0]:+.1f},{q(dd)[1]:+.1f}]")
    for name, x in [("moderator", None), ("vote", None)]:
        pass
    _, _, pj = mcnemar(jp.astype(bool), jg.astype(bool))
    _, _, pv = mcnemar(vp.astype(bool), vg.astype(bool))
    print(f"     McNemar pramana vs generic: moderator p={pj:.2g}, vote p={pv:.2g}")
    spread = lambda f: [np.mean([f(r) for r in rows(m, pnl)]) for pnl in PANELS]
    sj = spread(lambda r: r["label"] == r["gold"])
    sv = spread(lambda r: vote(r1(r)) == r["gold"])
    print(f"     range over the 4 panels: moderator {100*(max(sj)-min(sj)):.1f} pts "
          f"({', '.join(f'{p} {x:.3f}' for p, x in zip(PANELS, sj))}); vote {100*(max(sv)-min(sv)):.1f} pts "
          f"({', '.join(f'{p} {x:.3f}' for p, x in zip(PANELS, sv))})")

print("\n3) Where they differ: items the moderator gets right and the vote wrong (and vice versa)")
for m in MODELS:
    for pnl in PANELS:
        rs = rows(m, pnl)
        mod_only = [r for r in rs if r["label"] == r["gold"] and vote(r1(r)) != r["gold"]]
        vote_only = [r for r in rs if vote(r1(r)) == r["gold"] and r["label"] != r["gold"]]
        mo_ins = sum(r["gold"] == "insufficient" for r in mod_only)
        vo_abst = sum(r["label"] == "insufficient" for r in vote_only)
        vo_agree = sum(len({x["v"] for x in r1(r) if x["v"] != "SILENT"}) == 1
                       and sum(x["v"] != "SILENT" for x in r1(r)) >= 2 for r in vote_only)
        print(f"  {m:15} {pnl:16} moderator-only {len(mod_only):3d} (gold insufficient {mo_ins:3d}) | "
              f"vote-only {len(vote_only):3d} (moderator abstained {vo_abst:3d}; >=2 members answered and all agreed "
              f"{vo_agree:3d})")

print("\n4) Abstention: rate and precision (gold insufficient among abstentions)")
for m in MODELS:
    for pnl in PANELS:
        rs = rows(m, pnl)
        ins = sum(r["gold"] == "insufficient" for r in rs)
        for name, lab in [("moderator", lambda r: r["label"]), ("vote", lambda r: vote(r1(r)))]:
            ab = [r for r in rs if lab(r) == "insufficient"]
            prec = sum(r["gold"] == "insufficient" for r in ab) / len(ab) if ab else float("nan")
            rec = sum(r["gold"] == "insufficient" for r in ab) / ins if ins else float("nan")
            print(f"  {m:15} {pnl:16} {name:9} abstains {len(ab)/len(rs):.3f} precision {prec:.2f} recall {rec:.2f}")

print("\n5) Calls per item: full panel vs round 1 only (the vote needs only round 1)")
for m in MODELS:
    for pnl in PANELS:
        rs = rows(m, pnl)
        print(f"  {m:15} {pnl:16} panel calls {np.mean([r['calls'] for r in rs]):.2f}  rounds {np.mean([r['rounds'] for r in rs]):.2f}"
              f"  round-1 member replies {np.mean([len(r1(r)) for r in rs]):.1f}  tokens {np.mean([r['tokens'] for r in rs]):,.0f}")
