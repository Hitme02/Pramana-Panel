"""Score the moderator-prompt variants (GPU study) against the logged runs. No model calls.

    PYTHONPATH=src .venv/bin/python scripts/pe_paper/collect_judges.py --out results/pe_paper/judge_results.jsonl
    uv run --with numpy --with scipy --with matplotlib python scripts/pe_paper/analyze_judges.py

Writes results/pe_paper/judge_analysis.txt, paper_pe/tables/ablation.tex, paper_pe/figs/fig_variants.{pdf,png}.
Only claims that have every variant of a (judge, members, panel) cell are compared, so a run stopped by
the time budget still gives paired comparisons.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/pe_paper"
V2L = {"SUPPORT": "supported", "REFUTE": "contradicted", "MIXED": "mixed", "SILENT": "insufficient"}
SLUG = {"qwen": "qwen2.5-14b-8k", "llama": "llama3.1-8b-8k"}
VARIANTS = ["full", "novote", "tally", "notax", "plain", "min"]
VNAME = {"full": "Full (frozen)", "novote": "No vote rule", "tally": "+ Vote tally", "notax": "No defect list",
         "plain": "Plain wording", "min": "Minimal"}
VTEX = {"full": "\\textsc{full}", "novote": "\\textsc{no-vote-rule}", "tally": "\\textsc{tally}",
        "notax": "\\textsc{no-taxonomy}", "plain": "\\textsc{plain}", "min": "\\textsc{minimal}"}
PNAME = {"pramana": "Evidence-type roles", "generic": "No roles", "expertise": "Expert personas"}
MNAME = {"qwen": "Qwen2.5-14B", "llama": "Llama-3.1-8B", "qwen32b": "Qwen2.5-32B", "gemma31b": "Gemma-4-31B"}

all_rows = [json.loads(line) for line in open(sys.argv[1] if len(sys.argv) > 1 else RES / "judge_results.jsonl")]
rows = [x for x in all_rows if x.get("sample", 1) == 1]  # the main analysis uses each call's first sample
logs = {}
for r in json.load(open(RES / "logs.json")):
    logs[(r["model"], r["cond"], r["item"])] = r


def r1(rec):
    return [x for x in rec["positions"] if x["r"] == 1]


def vote(rec):
    v = Counter(x["v"] for x in r1(rec) if x["v"] != "SILENT").most_common()
    if not v or (len(v) > 1 and v[0][1] == v[1][1]):
        return "insufficient"
    return V2L[v[0][0]]


def agreed(rec):
    ans = [x["v"] for x in r1(rec) if x["v"] != "SILENT"]
    return len(ans) >= 2 and len(set(ans)) == 1


def logged_r1(rec):
    j = rec["judges"][0]
    return "insufficient" if j["dec"] == "samsaya" else j["v"]


def mcnemar(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    return n01, n10, (binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0)


def holm(ps):
    order, adj, run = np.argsort(ps), np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def kappa(x, y):
    labs = sorted(set(x) | set(y))
    po = np.mean([a == b for a, b in zip(x, y)])
    pe = sum((x.count(lab) / len(x)) * (y.count(lab) / len(y)) for lab in labs)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


cells = defaultdict(lambda: defaultdict(dict))  # (judge, members, panel, window) -> variant -> item -> row
for x in rows:
    cells[(x["judge"], x["transcripts"], x["panel"], x["window"])][x["variant"]][x["item"]] = x

out = []
p = out.append
table_rows = []
fig_data = {}
for key in sorted(cells, key=lambda k: (k[3], k[0] != k[1], k[0], k[1], k[2])):
    judge, members, panel, window = key
    by_v = cells[key]
    vs = [v for v in VARIANTS if v in by_v]
    items = sorted(set.intersection(*[set(by_v[v]) for v in vs]))
    if not items:
        continue
    recs = {i: logs[(SLUG[members], panel, i)] for i in items}
    gold = [recs[i]["gold"] for i in items]
    ref_vote = [vote(recs[i]) == g for i, g in zip(items, gold)]
    ref_log = [logged_r1(recs[i]) == g for i, g in zip(items, gold)]
    ref_final = [recs[i]["label"] == g for i, g in zip(items, gold)]
    n_ins = sum(g == "insufficient" for g in gold)
    agree_items = [i for i in items if agreed(recs[i])]
    p(f"\n=== moderator {judge} on {members} members, {panel} panel, {window}: {len(items)} claims with all of {vs} ===")
    p(f"  reference: round-1 vote {np.mean(ref_vote):.3f}; logged round-1 moderator {np.mean(ref_log):.3f}; "
      f"logged final panel {np.mean(ref_final):.3f}; gold insufficient {n_ins}; claims where >=2 members answered "
      f"and all agreed {len(agree_items)}")
    full_ok = [by_v["full"][i]["label"] == g for i, g in zip(items, gold)] if "full" in by_v else None
    tests = []
    stats = {}
    for v in vs:
        lab = [by_v[v][i]["label"] for i in items]
        ok = [a == g for a, g in zip(lab, gold)]
        ab = [a == "insufficient" for a in lab]
        prec = sum(a and g == "insufficient" for a, g in zip(ab, gold)) / max(1, sum(ab))
        rec_ = sum(a and g == "insufficient" for a, g in zip(ab, gold)) / max(1, n_ins)
        bad = sum(by_v[v][i]["error"] is not None for i in items)
        spur = sum(by_v[v][i]["label"] == "insufficient" for i in agree_items)
        vs_vote = mcnemar(ref_vote, ok)
        stats[v] = dict(acc=np.mean(ok), ab=np.mean(ab), prec=prec, rec=rec_, bad=bad, spur=spur,
                        spur_rate=spur / max(1, len(agree_items)), vs_vote=vs_vote, ok=ok)
        if v != "full" and full_ok is not None:
            tests.append((v, mcnemar(full_ok, ok)))
    adj = dict(zip([t[0] for t in tests], holm(np.array([t[1][2] for t in tests])))) if tests else {}
    for v in vs:
        s = stats[v]
        d = ""
        if v in adj:
            n01, n10, pv = dict(tests)[v]
            d = f" vs full {100*(s['acc']-stats['full']['acc']):+5.1f} (gains {n01}, losses {n10}, p={pv:.2g}, Holm {adj[v]:.2g})"
        p(f"  {v:7} acc {s['acc']:.3f}{d}; vs vote {100*(s['acc']-np.mean(ref_vote)):+5.1f} (p={s['vs_vote'][2]:.2g}); "
          f"abstain {s['ab']:.3f} prec {s['prec']:.2f} recall {s['rec']:.2f}; abstains on agreed claims "
          f"{s['spur']}/{len(agree_items)}; unparsed {s['bad']}")
    if "full" in by_v:
        fresh = [by_v["full"][i]["label"] for i in items]
        logged = [logged_r1(recs[i]) for i in items]
        if judge == members:
            p(f"  test-retest: fresh FULL vs logged round-1 moderator agree {np.mean([a == b for a, b in zip(fresh, logged)]):.3f}, "
              f"kappa {kappa(fresh, logged):.2f}")
    defs = Counter(d for v in ["full"] if v in by_v for i in items for d in by_v[v][i].get("defects", []))
    if defs:
        p(f"  defects named by FULL: {dict(defs.most_common())}")
    if judge == members and window == "first100":
        fig_data[(judge, panel)] = dict(stats={v: stats[v]["acc"] for v in vs}, vote=np.mean(ref_vote),
                                        logged=np.mean(ref_log), n=len(items))
        for v in vs:
            s = stats[v]
            dv = "" if v == "full" else f"{100*(s['acc']-stats['full']['acc']):+.1f}".replace("-", "$-$")
            ph = "" if v == "full" else (f"{adj[v]:.2f}" if adj[v] >= 0.01 else "$<$0.01")
            table_rows.append((judge, panel, v, f"{100*s['acc']:.1f}", dv, ph, f"{100*s['ab']:.0f}",
                               f"{100*s['spur_rate']:.0f}", str(s["bad"]), len(items),
                               f"{100*np.mean(ref_vote):.1f}"))



def boot_ci(d, b=10000, seed=0):
    """95% percentile bootstrap CI (points) of a mean, resampling claims."""
    d = np.asarray(d, float)
    s = d[np.random.default_rng(seed).integers(0, len(d), (b, len(d)))].mean(axis=1)
    return 100 * np.percentile(s, 2.5), 100 * np.percentile(s, 97.5)


def fmt(d):
    lo, hi = boot_ci(d)
    return f"{100 * np.mean(d):+.1f} (CI {lo:+.1f} to {hi:+.1f})"


p("\n=== role-family gap: evidence-type minus role-free accuracy (points) on the same claims, 95% bootstrap CI ===")
for judge, window in sorted({(k[0], k[3]) for k in cells if k[0] == k[1]}):
    a, b = cells.get((judge, judge, "pramana", window)), cells.get((judge, judge, "generic", window))
    if not a or not b:
        continue
    vs = [v for v in VARIANTS if v in a and v in b]
    items = sorted(set.intersection(*[set(a[v]) & set(b[v]) for v in vs]))
    if not items:
        continue
    gap = {v: np.array([a[v][i]["label"] == a[v][i]["gold"] for i in items], float)
           - np.array([b[v][i]["label"] == b[v][i]["gold"] for i in items], float) for v in vs}
    gold = {i: a[vs[0]][i]["gold"] for i in items}
    vote_gap = np.array([vote(logs[(SLUG[judge], "pramana", i)]) == gold[i] for i in items], float) \
        - np.array([vote(logs[(SLUG[judge], "generic", i)]) == gold[i] for i in items], float)
    p(f"  moderator {judge}, {window}, {len(items)} claims")
    for v in vs:
        p(f"    {v:7} gap {fmt(gap[v])}")
    p(f"    vote    gap {fmt(vote_gap)}")
    if "full" in gap and "min" in gap:
        p(f"    gap under FULL minus gap under MINIMAL {fmt(gap['full'] - gap['min'])}")

p("\n=== the same transcripts, the other model as moderator: its FULL against the members' own model's FULL ===")
for judge, members, panel, window in sorted(k for k in cells if k[0] != k[1]):
    other, own = cells[(judge, members, panel, window)].get("full"), cells.get((members, members, panel, window))
    own = own.get("full") if own else None
    if not other or not own:
        continue
    items = sorted(set(other) & set(own))
    o = [other[i]["label"] == other[i]["gold"] for i in items]
    s = [own[i]["label"] == own[i]["gold"] for i in items]
    vt = [vote(logs[(SLUG[members], panel, i)]) == other[i]["gold"] for i in items]
    n01, n10, pv = mcnemar(s, o)
    p(f"  {judge} judging {members} members, {panel} panel, {window}, {len(items)} claims: {100 * np.mean(o):.1f} "
      f"against {members}'s own {100 * np.mean(s):.1f} ({100 * (np.mean(o) - np.mean(s)):+.1f}, gains {n01}, "
      f"losses {n10}, p={pv:.2g}); round-1 vote {100 * np.mean(vt):.1f}")

# ---- repeated samples of the same call (own nonce, hence own seed) ----
rep = defaultdict(lambda: defaultdict(dict))  # (judge, members, panel, window, variant) -> sample -> item -> row
for x in all_rows:
    rep[(x["judge"], x["transcripts"], x["panel"], x["window"], x["variant"])][x.get("sample", 1)][x["item"]] = x
means = {}  # key -> item -> share of samples that were right
for key in sorted(k for k, v in rep.items() if len(v) > 1):
    by_s = rep[key]
    ss = sorted(by_s)
    items = sorted(set.intersection(*[set(by_s[s]) for s in ss]))
    if not items:
        continue
    if not means:
        p("\n=== repeated samples: the same moderator call sampled again ===")
    labs = [[by_s[s][i]["label"] for i in items] for s in ss]
    gold = [by_s[ss[0]][i]["gold"] for i in items]
    okm = np.array([[lab == g for lab, g in zip(row, gold)] for row in labs], float)  # samples x claims
    maj = []
    for col in zip(*labs):  # the label most samples gave; a tie keeps the first sample's
        c = Counter(col).most_common()
        maj.append(c[0][0] if len(c) == 1 or c[0][1] > c[1][1] else col[0])
    kap = np.mean([kappa(labs[a], labs[b]) for a in range(len(ss)) for b in range(a + 1, len(ss))])
    means[key] = dict(zip(items, okm.mean(axis=0)))
    p(f"  moderator {key[0]} on {key[1]} members, {key[2]} panel, {key[3]}, {key[4]}: {len(items)} claims x "
      f"{len(ss)} samples; accuracy per sample {', '.join(f'{100 * a:.1f}' for a in okm.mean(axis=1))}; "
      f"mean {100 * okm.mean():.1f}; majority label {100 * np.mean([m == g for m, g in zip(maj, gold)]):.1f}; "
      f"abstain {100 * np.mean([[lab == 'insufficient' for lab in row] for row in labs]):.1f}; "
      f"mean pairwise kappa {kap:.2f}")
for (j, m, pnl, w, v) in sorted(means):
    if v == "min" and (j, m, pnl, w, "full") in means:
        a, b = means[(j, m, pnl, w, "min")], means[(j, m, pnl, w, "full")]
        common = sorted(set(a) & set(b))
        p(f"  {j} on {m}, {pnl}, {w}: MINIMAL minus FULL, averaged over samples, {len(common)} claims: "
          f"{fmt([a[i] - b[i] for i in common])}")
for (j, m, w) in sorted({(k[0], k[1], k[3]) for k in means}):
    keys = {(pnl, v): (j, m, pnl, w, v) for pnl in ("pramana", "generic") for v in ("full", "min")}
    if not all(k in means for k in keys.values()):
        continue
    common = sorted(set.intersection(*[set(means[k]) for k in keys.values()]))
    g = {v: np.array([means[keys[("pramana", v)]][i] - means[keys[("generic", v)]][i] for i in common])
         for v in ("full", "min")}
    p(f"  {j} on {m}, {w}: role-family gap averaged over samples, {len(common)} claims: FULL {fmt(g['full'])}; "
      f"MINIMAL {fmt(g['min'])}; FULL minus MINIMAL {fmt(g['full'] - g['min'])}")

# ---- what the paper reports: accuracy averaged over every sample of a call (1 to 3), same claims per panel ----
def per_claim(judge, members, panel, v, what, window="first100"):
    """claim -> share of samples that were right ('ok') or abstained ('ab')."""
    by_s = rep.get((judge, members, panel, window, v), {})
    if not by_s:
        return {}
    ids = set.intersection(*[set(r) for r in by_s.values()])
    hit = (lambda x: x["label"] == x["gold"]) if what == "ok" else (lambda x: x["label"] == "insufficient")
    return {i: float(np.mean([hit(r[i]) for r in by_s.values()])) for i in ids}


def flip_p(d, b=200000, seed=0):
    """Two-sided paired sign-flip test; on single samples (differences of -1, 0, 1) it is exact McNemar."""
    d = np.asarray(d, float)
    d = d[d != 0]
    if not len(d):
        return 1.0
    if set(np.abs(d)) == {1.0}:
        return binomtest(int((d > 0).sum()), len(d), 0.5).pvalue
    rng, hits, left = np.random.default_rng(seed), 0, b
    while left:
        n = min(left, 20000)
        hits += int((np.abs(rng.choice([-1.0, 1.0], (n, len(d))) @ d) >= abs(d.sum()) - 1e-9).sum())
        left -= n
    return (hits + 1) / (b + 1)


def panel_stats(judge, members, panel):
    vs = [v for v in VARIANTS if per_claim(judge, members, panel, v, "ok")]
    if "full" not in vs:
        return None
    ok = {v: per_claim(judge, members, panel, v, "ok") for v in vs}
    ab = {v: per_claim(judge, members, panel, v, "ab") for v in vs}
    ids = sorted(set.intersection(*[set(x) for x in ok.values()]))
    gold = {i: next(iter(rep[(judge, members, panel, "first100", "full")].values()))[i]["gold"] for i in ids}
    votes = {i: vote(logs[(SLUG[members], panel, i)]) for i in ids}
    others = [v for v in vs if v != "full"]
    ps = {v: flip_p([ok[v][i] - ok["full"][i] for i in ids]) for v in others}
    adj_ = dict(zip(others, holm(np.array([ps[v] for v in others])))) if others else {}
    return dict(ids=ids, vs=vs, ok=ok, ab=ab, holm=adj_, acc={v: np.mean([ok[v][i] for i in ids]) for v in vs},
                abst={v: np.mean([ab[v][i] for i in ids]) for v in vs},
                vote={i: float(votes[i] == gold[i]) for i in ids}, vote_acc=np.mean([votes[i] == gold[i] for i in ids]),
                vote_ab=np.mean([votes[i] == "insufficient" for i in ids]))


PANELS = [(m, pnl) for m in ("qwen", "llama") for pnl in ("pramana", "expertise", "generic")]
own = {k: st for k in PANELS if (st := panel_stats(k[0], k[0], k[1]))}
p("\n=== paper table: accuracy averaged over all samples of each call; Holm over the variants of a panel ===")
for (m, pnl), st in own.items():
    p(f"  {m}, {pnl}, {len(st['ids'])} claims: vote {100 * st['vote_acc']:.1f}; " + "; ".join(
        f"{v} {100 * st['acc'][v]:.1f}" + (f" ({100 * (st['acc'][v] - st['acc']['full']):+.1f}, Holm {st['holm'][v]:.2g}, "
        f"vs vote {100 * (st['acc'][v] - st['vote_acc']):+.1f})" if v != "full" else "") for v in st["vs"]))

for (m, pnl), st in own.items():
    agr = [i for i in st["ids"] if agreed(logs[(SLUG[m], pnl, i)])]
    parts = []
    for v in ("full", "plain", "min"):
        xs = [r[i] for r in rep[(m, m, pnl, "first100", v)].values() for i in st["ids"]]
        ab_, ins = [x for x in xs if x["label"] == "insufficient"], [x for x in xs if x["gold"] == "insufficient"]
        both = sum(x["gold"] == "insufficient" for x in ab_)
        parts.append(f"{v} abstains {100 * st['abst'][v]:.1f}%, on agreed claims {100 * np.mean([st['ab'][v][i] for i in agr]):.1f}%, "
                     f"precision {both / max(1, len(ab_)):.2f}, recall {both / len(ins):.2f}")
    p(f"  {m}, {pnl}: " + "; ".join(parts))

# A larger moderator (written before its replies were seen): per panel, and pooled over its panels with the claim as
# the resampling unit, because the same claims appear in every panel.
BIG = "gemma31b"
big = {k: st for k in PANELS if (st := panel_stats(BIG, k[0], k[1]))}
if big:
    p(f"\n=== larger moderator: {MNAME[BIG]}, FULL against MINIMAL against the vote ===")
    pooled = defaultdict(lambda: defaultdict(list))
    for (m, pnl), st in big.items():
        own_full = per_claim(m, m, pnl, "full", "ok")
        p(f"  {m} members, {pnl}, {len(st['ids'])} claims: FULL {100 * st['acc']['full']:.1f} (abstains {100 * st['abst']['full']:.0f}%); "
          f"MINIMAL {100 * st['acc']['min']:.1f} (abstains {100 * st['abst']['min']:.0f}%), Holm n/a, p={flip_p([st['ok']['min'][i] - st['ok']['full'][i] for i in st['ids']]):.2g}; "
          f"vote {100 * st['vote_acc']:.1f}; the members' own model with FULL {100 * np.mean([own_full[i] for i in st['ids']]):.1f}")
        for i in st["ids"]:
            pooled["MINIMAL minus FULL"][i].append(st["ok"]["min"][i] - st["ok"]["full"][i])
            pooled["FULL minus vote"][i].append(st["ok"]["full"][i] - st["vote"][i])
            pooled["MINIMAL minus vote"][i].append(st["ok"]["min"][i] - st["vote"][i])
    for name, d in pooled.items():
        whole = [np.mean(x) for x in d.values() if len(x) == len(big)]
        p(f"  pooled over {len(big)} panels, {len(whole)} claims: {name} {fmt(whole)}")
    # Added after the section above had been read: does the role-family gap depend on which model moderates?
    for m in ("qwen", "llama"):
        if (m, "pramana") not in big or (m, "generic") not in big:
            continue
        a, b = big[(m, "pramana")], big[(m, "generic")]
        ids = sorted(set(a["ids"]) & set(b["ids"]))
        for v in ("full", "min"):
            theirs = [per_claim(m, m, pnl, v, "ok") for pnl in ("pramana", "generic")]
            g = np.array([a["ok"][v][i] - b["ok"][v][i] for i in ids])
            o = np.array([theirs[0][i] - theirs[1][i] for i in ids])
            p(f"  {m} members, {v}, {len(ids)} claims: evidence-type minus role-free {fmt(g)} under {MNAME[BIG]}, "
              f"{fmt(o)} under the members' own model; change {fmt(g - o)}")
        vt = [a["vote"][i] - b["vote"][i] for i in ids]
        p(f"  {m} members, {len(ids)} claims: evidence-type minus role-free {fmt(vt)} under the vote")

# The larger model answering alone, without the members' answers (written before its replies were seen).
alone_file = RES / "gemma_alone.jsonl"
if big and alone_file.exists():
    alone = {r["item"]: r for r in map(json.loads, alone_file.read_text().splitlines())}
    ok1 = {i: float(r["label"] == r["gold"]) for i, r in alone.items()}
    p(f"\n=== {MNAME[BIG]} alone (frozen single-answer prompt), {len(alone)} claims: accuracy {100 * np.mean(list(ok1.values())):.1f}, "
      f"abstains {100 * np.mean([r['label'] == 'insufficient' for r in alone.values()]):.0f}%, unparsed {sum(r['error'] is not None for r in alone.values())} ===")
    pooled = defaultdict(lambda: defaultdict(list))
    for (m, pnl), st in big.items():
        ids = [i for i in st["ids"] if i in ok1]
        for name, side in (("FULL", st["ok"]["full"]), ("MINIMAL", st["ok"]["min"]), ("vote", st["vote"])):
            d = [side[i] - ok1[i] for i in ids]
            p(f"  {m} members, {pnl}: {name} minus alone {fmt(d)}, p={flip_p(d):.2g}")
            for i, x in zip(ids, d):
                pooled[name][i].append(x)
    for name, d in pooled.items():
        whole = [np.mean(x) for x in d.values() if len(x) == len(big)]
        p(f"  pooled over {len(big)} panels, {len(whole)} claims: {name} minus alone {fmt(whole)}")

text = "\n".join(out)
(RES / "judge_analysis.txt").write_text(text + "\n")
print(text)

# ---- LaTeX table: all own-model panels side by side ----
if own:
    tdir = ROOT / "paper_pe/tables"
    tdir.mkdir(exist_ok=True)
    ms = [m for m in ("qwen", "llama") if any(k[0] == m for k in own)]
    cols = [k for m in ms for k in own if k[0] == m]
    short = {"pramana": "Evid.", "expertise": "Exp.", "generic": "None"}
    L = ["\\begin{table}[t]",
         "\\caption{Moderator-prompt ablation: each model re-judging its own panels' round-1 answers (260 claims per "
         "panel; \\textsc{full} and \\textsc{minimal} on Llama's Evid.\\ and None panels are means of three samples). Evid.: evidence-type roles; Exp.: expert personas; None: no roles. $^*$: differs from \\textsc{full} "
         "(paired test, Holm over the five variants, $p<0.05$).}",
         "\\label{tab:ablation}", "\\centering", "\\setlength{\\tabcolsep}{3.5pt}", "\\footnotesize",
         "\\begin{tabular}{l" + "".join("r" * sum(k[0] == m for k in cols) for m in ms) + "}", "\\toprule",
         " & " + " & ".join(f"\\multicolumn{{{sum(k[0] == m for k in cols)}}}{{c}}{{{MNAME[m]}}}" for m in ms) + " \\\\",
         " & " + " & ".join(short[k[1]] for k in cols) + " \\\\", "\\midrule",
         f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\textit{{Accuracy (\\%)}}}} \\\\",
         "Vote (no prompt) & " + " & ".join(f"{100 * own[k]['vote_acc']:.1f}" for k in cols) + " \\\\"]
    for v in VARIANTS:
        L.append(f"{VTEX[v]} & " + " & ".join(
            f"{100 * own[k]['acc'][v]:.1f}" + ("\\rlap{$^*$}" if own[k]["holm"].get(v, 1) < 0.05 else "") for k in cols) + " \\\\")
    L += ["\\midrule", f"\\multicolumn{{{len(cols) + 1}}}{{l}}{{\\textit{{Abstention rate (\\%)}}}} \\\\",
          "Vote (no prompt) & " + " & ".join(f"{100 * own[k]['vote_ab']:.0f}" for k in cols) + " \\\\"]
    for v in ("full", "plain", "min"):
        L.append(f"{VTEX[v]} & " + " & ".join(f"{100 * own[k]['abst'][v]:.0f}" for k in cols) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (tdir / "ablation.tex").write_text("\n".join(L) + "\n")
    print("\nwrote paper_pe/tables/ablation.tex")

# ---- figure: the full prompt, the three-sentence prompt and the vote, panel by panel ----
if own:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                         "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                         "axes.linewidth": 0.6, "ytick.major.width": 0})
    blue, orange = "#257de0", "#f47230"  # as in Figure 3: the moderator is blue, the vote orange
    groups = [(f"{MNAME[m]} moderates its own panel", [(k[1], own[k]) for k in own if k[0] == m]) for m in ("qwen", "llama")]
    groups += [(f"{MNAME[BIG]} moderates {MNAME[m]}'s panel", [(k[1], big[k]) for k in big if k[0] == m]) for m in ("qwen", "llama")]
    y, ticks, heads = 0.0, [], []
    rows_ = []
    for title, g in groups:
        if not g:
            continue
        heads.append((y, title))
        y -= 1
        for pnl, st in g:
            rows_.append((y, st))
            ticks.append((y, PNAME[pnl]))
            y -= 1
        y -= 0.25
    fig, ax = plt.subplots(figsize=(3.5, 0.135 * -y + 0.72))
    for yy, st in rows_:
        a, b = st["acc"]["full"], st["acc"]["min"]
        ax.plot([a, b], [yy, yy], color="#c9d9ee", lw=1.6, zorder=1, solid_capstyle="round")
        ax.plot([st["vote_acc"]] * 2, [yy - 0.38, yy + 0.38], color=orange, lw=1.8, zorder=2)
        ax.scatter([a], [yy], s=20, color=blue, edgecolor="white", lw=0.7, zorder=3)
        ax.scatter([b], [yy], s=17, facecolor="white", edgecolor=blue, lw=1.2, zorder=4)
    xs = [x for _, st in rows_ for x in (st["acc"]["full"], st["acc"]["min"], st["vote_acc"])]
    lo, hi = np.floor(min(xs) * 20) / 20 - 0.01, np.ceil(max(xs) * 20) / 20 + 0.01
    ax.set_xlim(lo, hi)
    ax.set_ylim(y + 0.6, 0.6)
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7)
    for yy, title in heads:
        ax.text(lo, yy, title, fontsize=7, fontweight="bold", color="#333333", va="center")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{100 * x:.0f}"))
    ax.tick_params(axis="x", labelsize=7)
    ax.grid(axis="x", color="#eeeeee", lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.set_xlabel("Accuracy (%)", fontsize=7.5)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    handles = [Line2D([], [], marker="o", ls="", color=blue, markersize=4.5, label="Full moderator prompt"),
               Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=blue, markersize=4.3, label="Three-sentence prompt"),
               Line2D([], [], color=orange, lw=1.8, marker="|", ls="", markersize=7, markeredgewidth=1.8, label="Vote")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=6.8, handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.17 / fig.get_figheight()), pad=0.3)
    for ext in ["pdf", "png"]:
        fig.savefig(ROOT / f"paper_pe/figs/fig_variants.{ext}", dpi=300)
    print("wrote paper_pe/figs/fig_variants")
