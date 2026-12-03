"""Aggregation-gap analysis on logged panel runs. Zero model calls.

usage: uv run --with numpy --with scipy --with scikit-learn python analyze.py logs.json
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression

V2L = {"SUPPORT": "supported", "REFUTE": "contradicted", "MIXED": "mixed", "SILENT": "insufficient"}
LABELS = ["supported", "contradicted", "mixed", "insufficient"]
VERDICTS = ["SUPPORT", "REFUTE", "MIXED", "SILENT"]
PANELS = ["pramana", "expertise", "expertise-indep", "generic"]
EVID = ["scifact", "averitec", "iks"]
rng = np.random.default_rng(0)

data = json.load(open(sys.argv[1]))
WINDOW = sys.argv[2] if len(sys.argv) > 2 else "first100"  # first100 (+ IKS) | rep (Qwen test items 101-170)


def in_window(r):
    if r["dataset"] == "iks":
        return WINDOW == "first100"
    return r["idx"] < 100 if WINDOW == "first100" else 100 <= r["idx"] < 170


by = defaultdict(dict)  # (model, dataset, cond) -> item -> record
for r in data:
    if in_window(r):
        by[(r["model"], r["dataset"], r["cond"])][r["item"]] = r
if WINDOW == "rep":
    EVID = ["scifact", "averitec"]
print(f"window: {WINDOW}; datasets {EVID}")
MODELS = sorted({m for (m, _, _) in by}, reverse=True)


def rnd(r, k):
    return sorted([x for x in r["positions"] if x["r"] == k], key=lambda x: x["m"])


def r1(r):
    return rnd(r, 1)


def fin(r):
    return rnd(r, max(x["r"] for x in r["positions"]))


def maj(pos):
    v = Counter(x["v"] for x in pos if x["v"] != "SILENT").most_common()
    if not v or (len(v) > 1 and v[0][1] == v[1][1]):
        return "insufficient", 0.5
    w = v[0][0]
    return V2L[w], float(np.mean([x["c"] for x in pos if x["v"] == w]))


def confw(pos):
    s = Counter()
    for x in pos:
        if x["v"] != "SILENT":
            s[x["v"]] += x["c"]
    v = s.most_common()
    if not v or (len(v) > 1 and math.isclose(v[0][1], v[1][1])):
        return "insufficient", 0.5
    return V2L[v[0][0]], v[0][1] / max(1e-9, sum(s.values()))


def oracle(pos, g):
    return any(V2L[x["v"]] == g for x in pos)


def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def boot_diff(a, b, n=5000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def aurc(conf, correct, abstained):
    """Risk-coverage as in the project: answered items by confidence; abstentions never covered."""
    order = sorted([(c, k) for c, k, a in zip(conf, correct, abstained) if not a], key=lambda t: -t[0])
    n = len(conf)
    if not order:
        return float("nan")
    risks, errs = [], 0
    for i, (c, k) in enumerate(order, 1):
        errs += not k
        risks.append(errs / i)
    # area over the coverage reached, coverage step 1/n
    return float(np.sum(risks) / n)


# ---------- features for the learned aggregator ----------
def feats(r, panel):
    pos = r1(r)
    f = []
    if panel == "generic":  # exchangeable members: counts and mean confidence per verdict
        for v in VERDICTS:
            xs = [x for x in pos if x["v"] == v]
            f += [len(xs), np.mean([x["c"] for x in xs]) if xs else 0.0]
    else:  # role slots in a fixed order: which role said what
        for x in pos:
            f += [1.0 * (x["v"] == v) for v in VERDICTS] + [x["c"] if x["v"] != "SILENT" else 0.0]
        for v in VERDICTS:
            f.append(sum(x["v"] == v for x in pos))
    return f


def learned_lodo(model, panel, datasets=EVID, C=1.0):
    """Leave-one-dataset-out: train on the other evidence datasets, predict the held-out one."""
    out = {}
    for held in datasets:
        tr = [r for d in datasets if d != held for r in by[(model, d, panel)].values()]
        te = list(by[(model, held, panel)].values())
        Xtr = np.array([feats(r, panel) for r in tr]); ytr = [r["gold"] for r in tr]
        clf = LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr)
        P = clf.predict_proba(np.array([feats(r, panel) for r in te]))
        for r, pr in zip(te, P):
            k = int(np.argmax(pr))
            out[(held, r["item"])] = (clf.classes_[k], float(pr[k]))
    return out


def learned_cv(model, panel, datasets=EVID, folds=5, C=1.0):
    rs = [r for d in datasets for r in by[(model, d, panel)].values()]
    perm = rng.permutation(len(rs))
    out = {}
    for f in range(folds):
        te_i = set(perm[f::folds].tolist())
        tr = [rs[i] for i in range(len(rs)) if i not in te_i]
        te = [rs[i] for i in sorted(te_i)]
        clf = LogisticRegression(C=C, max_iter=5000).fit(np.array([feats(r, panel) for r in tr]),
                                                         [r["gold"] for r in tr])
        P = clf.predict_proba(np.array([feats(r, panel) for r in te]))
        for r, pr in zip(te, P):
            k = int(np.argmax(pr))
            out[(r["dataset"], r["item"])] = (clf.classes_[k], float(pr[k]))
    return out


def section(t):
    print("\n" + "=" * 100 + "\n" + t + "\n" + "=" * 100)


# ---------- A. aggregation gap, pooled over the evidence datasets ----------
section("A. Pooled SciFact+AVeriTeC+IKS: oracle ceiling vs what each decision rule realizes (accuracy)")
summary = {}
for model in MODELS:
    print(f"\n--- {model} ---")
    print(f"{'panel':16} {'n':>4} {'oracle':>7} {'LLMjudge':>8} {'R1maj':>6} {'FINmaj':>6} {'R1confw':>7} "
          f"{'learnLODO':>9} {'learnCV':>7} | {'cot':>5} {'sc':>5} {'debate':>6}")
    for panel in PANELS:
        lodo = learned_lodo(model, panel); cv = learned_cv(model, panel)
        rows = [(d, r) for d in EVID for r in by[(model, d, panel)].values()]
        g = [r["gold"] for _, r in rows]
        res = dict(
            oracle=[oracle(r1(r), gi) for (_, r), gi in zip(rows, g)],
            judge=[r["label"] == gi for (_, r), gi in zip(rows, g)],
            r1maj=[maj(r1(r))[0] == gi for (_, r), gi in zip(rows, g)],
            finmaj=[maj(fin(r))[0] == gi for (_, r), gi in zip(rows, g)],
            confw=[confw(r1(r))[0] == gi for (_, r), gi in zip(rows, g)],
            lodo=[lodo[(d, r["item"])][0] == gi for (d, r), gi in zip(rows, g)],
            cv=[cv[(d, r["item"])][0] == gi for (d, r), gi in zip(rows, g)],
        )
        base = {}
        for c in ["cot", "sc", "debate"]:
            base[c] = [by[(model, d, c)][r["item"]]["label"] == gi for (d, r), gi in zip(rows, g)]
        summary[(model, panel)] = (rows, g, res, base, lodo, cv)
        m = {k: np.mean(v) for k, v in {**res, **base}.items()}
        print(f"{panel:16} {len(rows):4d} {m['oracle']:7.3f} {m['judge']:8.3f} {m['r1maj']:6.3f} {m['finmaj']:6.3f} "
              f"{m['confw']:7.3f} {m['lodo']:9.3f} {m['cv']:7.3f} | {m['cot']:5.3f} {m['sc']:5.3f} {m['debate']:6.3f}")

section("B. Paired tests (McNemar exact; bootstrap 95% CI of the accuracy difference, points)")
for model in MODELS:
    print(f"\n--- {model} ---")
    for panel in PANELS:
        rows, g, res, base, *_ = summary[(model, panel)]
        for a, b in [("r1maj", "judge"), ("lodo", "judge"), ("lodo", "sc"), ("r1maj", "sc"), ("judge", "sc")]:
            A = res.get(a, base.get(a)); B = res.get(b, base.get(b))
            n01, n10, p = mcnemar(B, A)
            lo, hi = boot_diff(A, B)
            print(f"{panel:16} {a:>6} - {b:<6} {100*(np.mean(A)-np.mean(B)):+6.1f} [{100*lo:+5.1f},{100*hi:+5.1f}]"
                  f"  wins {n01:3d} losses {n10:3d}  p={p:.4f}")

# ---------- C. Per-dataset view ----------
section("C. Per dataset: LLM judge vs R1 majority vs learned (LODO) vs SC")
for model in MODELS:
    for panel in ["pramana", "generic"]:
        rows, g, res, base, lodo, cv = summary[(model, panel)]
        for d in EVID:
            ix = [i for i, (dd, _) in enumerate(rows) if dd == d]
            f = lambda v: np.mean([v[i] for i in ix])
            print(f"{model:15} {panel:9} {d:9} n={len(ix):3d} oracle {f(res['oracle']):.3f} judge {f(res['judge']):.3f} "
                  f"r1maj {f(res['r1maj']):.3f} lodo {f(res['lodo']):.3f} sc {f(base['sc']):.3f} cot {f(base['cot']):.3f}")

# ---------- D. Where does the judge lose? ----------
section("D. Items where R1 majority is right but the LLM judge is wrong: what did the judge do?")
for model in MODELS:
    for panel in PANELS:
        rows, g, res, *_ = summary[(model, panel)]
        lost = [(r, gi) for (d, r), gi, a, b in zip(rows, g, res["r1maj"], res["judge"]) if a and not b]
        won = [(r, gi) for (d, r), gi, a, b in zip(rows, g, res["r1maj"], res["judge"]) if b and not a]
        abst = sum(r["label"] == "insufficient" for r, _ in lost)
        unan = sum(len({x["v"] for x in r1(r) if x["v"] != "SILENT"}) == 1 and sum(x["v"] != "SILENT" for x in r1(r)) >= 2
                   for r, _ in lost)
        wonabst = sum(gi == "insufficient" for r, gi in won)
        print(f"{model:15} {panel:16} judge loses {len(lost):3d} (abstains {abst:3d}; R1 unanimous>=2 {unan:3d}) "
              f"| judge wins {len(won):3d} (gold insufficient {wonabst:3d})")

# ---------- E. Shapley attribution of role prompts (R1 majority and oracle) ----------
section("E. Exact Shapley value of each member (round 1 is blind, so every sub-panel is observable)")


def subset_acc(rows, g, members, rule):
    tot = 0
    for (_, r), gi in zip(rows, g):
        pos = [x for x in r1(r) if x["m"] in members]
        if rule == "maj":
            tot += maj(pos)[0] == gi if pos else gi == "insufficient"
        else:
            tot += oracle(pos, gi)
    return tot / len(rows)


for model in MODELS:
    for panel in ["pramana", "expertise", "generic"]:
        rows, g, *_ = summary[(model, panel)]
        mem = sorted({x["m"] for _, r in rows for x in r1(r)})
        for rule in ["maj", "oracle"]:
            phi = {}
            n = len(mem)
            cache = {}
            for k in range(n + 1):
                for S in itertools.combinations(mem, k):
                    cache[frozenset(S)] = subset_acc(rows, g, set(S), rule)
            for i in mem:
                others = [m for m in mem if m != i]
                v = 0.0
                for k in range(n):
                    for S in itertools.combinations(others, k):
                        w = math.factorial(k) * math.factorial(n - k - 1) / math.factorial(n)
                        v += w * (cache[frozenset(S) | {i}] - cache[frozenset(S)])
                phi[i] = v
            singles = {i: cache[frozenset([i])] for i in mem}
            print(f"{model:15} {panel:9} {rule:6} full={cache[frozenset(mem)]:.3f} empty={cache[frozenset()]:.3f} | "
                  + "  ".join(f"{i}: φ={phi[i]:+.3f} solo={singles[i]:.3f}" for i in mem))

# ---------- F. Selective prediction: does the learned aggregator know when to abstain? ----------
section("F. Selective prediction (AURC, lower is better; abstain rate; abstention precision)")
for model in MODELS:
    for panel in ["pramana", "generic", "expertise"]:
        rows, g, res, base, lodo, cv = summary[(model, panel)]
        jl = [r["label"] for _, r in rows]; jc = [r["conf"] for _, r in rows]
        ll = [lodo[(d, r["item"])][0] for d, r in rows]; lc = [lodo[(d, r["item"])][1] for d, r in rows]
        sl = [by[(model, d, "sc")][r["item"]]["label"] for d, r in rows]
        sc_ = [by[(model, d, "sc")][r["item"]]["conf"] for d, r in rows]
        for name, L, Cf in [("judge", jl, jc), ("learned", ll, lc), ("sc", sl, sc_)]:
            corr = [a == b for a, b in zip(L, g)]
            ab = [a == "insufficient" for a in L]
            prec = sum(a and gi == "insufficient" for a, gi in zip(ab, g)) / max(1, sum(ab))
            print(f"{model:15} {panel:9} {name:8} acc {np.mean(corr):.3f} AURC {aurc(Cf, corr, ab):.3f} "
                  f"abstain {np.mean(ab):.3f} abst-prec {prec:.2f} (gold insuff {sum(gi=='insufficient' for gi in g)})")

# ---------- G. Ablations already logged (qwen): remove one role, LLM judge vs majority on same replies ----------
section("G. Qwen ablations: panel minus one role, LLM judge vs R1 majority over the same 3 replies")
model = "qwen2.5-14b-8k"
for c in ["pramana", "pramana-minus-pratyaksa", "pramana-minus-anumana", "pramana-minus-upamana", "pramana-minus-sabda",
          "pramana-majority"]:
    rows = [(d, r) for d in EVID for r in by[(model, d, c)].values()]
    g = [r["gold"] for _, r in rows]
    j = np.mean([r["label"] == gi for (_, r), gi in zip(rows, g)])
    m = np.mean([maj(r1(r))[0] == gi for (_, r), gi in zip(rows, g)])
    tok = np.mean([r["tokens"] for _, r in rows])
    print(f"{c:26} n={len(rows)} LLMjudge {j:.3f}  R1maj {m:.3f}  tokens/item {tok:,.0f}")

# ---------- H. Cost ----------
section("H. Tokens and calls per item (evidence datasets)")
for model in MODELS:
    for c in PANELS + ["cot", "sc", "debate"]:
        rows = [r for d in EVID for r in by[(model, d, c)].values()]
        print(f"{model:15} {c:16} tokens {np.mean([r['tokens'] for r in rows]):8,.0f} calls {np.mean([r['calls'] for r in rows]):5.1f}")
