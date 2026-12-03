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
MNAME = {"qwen": "Qwen2.5-14B", "llama": "Llama-3.1-8B", "qwen32b": "Qwen2.5-32B"}

rows = [json.loads(line) for line in open(sys.argv[1] if len(sys.argv) > 1 else RES / "judge_results.jsonl")]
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

text = "\n".join(out)
(RES / "judge_analysis.txt").write_text(text + "\n")
print(text)

# ---- LaTeX table ----
if table_rows:
    tdir = ROOT / "paper_pe/tables"
    tdir.mkdir(exist_ok=True)
    L = ["\\begin{table}[t]",
         "\\caption{Moderator-prompt ablation: each model re-judging its own panels' round-1 transcripts "
         "(260 claims per panel). $\\Delta$: accuracy points against \\textsc{full} (exact McNemar, Holm over "
         "the five variants). Abst.: abstention rate (\\%). Agreed: of the claims on which two or more members "
         "answered and all gave the same verdict, the share (\\%) on which the moderator abstained.}",
         "\\label{tab:ablation}", "\\centering", "\\setlength{\\tabcolsep}{3pt}", "\\footnotesize",
         "\\begin{tabular}{lrrrrr}", "\\toprule",
         "Variant & Acc. & $\\Delta$ & $p_\\text{Holm}$ & Abst. & Agreed \\\\", "\\midrule"]
    last = None
    for (j, pnl, v, acc, dv, ph, ab, sp, bad, n, vt) in table_rows:
        if (j, pnl) != last:
            if last is not None:
                L.append("\\midrule")
            L.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{MNAME[j]}, {PNAME[pnl].lower()}; round-1 vote {vt}\\%}}}} \\\\")
            last = (j, pnl)
        L.append(f"{VTEX[v]} & {acc} & {dv} & {ph} & {ab} & {sp} \\\\")
    L += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (tdir / "ablation.tex").write_text("\n".join(L) + "\n")
    print("\nwrote paper_pe/tables/ablation.tex")

# ---- figure ----
if fig_data:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                         "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666",
                         "axes.linewidth": 0.6, "ytick.major.width": 0})
    keys = [k for k in [("qwen", "pramana"), ("qwen", "generic"), ("llama", "pramana"), ("llama", "generic"),
                        ("qwen", "expertise"), ("llama", "expertise")] if k in fig_data]
    ncol = 2
    nrow = (len(keys) + 1) // 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.5, 1.5 * nrow + 0.45), sharey=True, squeeze=False)
    allx = [x for k in keys for x in list(fig_data[k]["stats"].values()) + [fig_data[k]["vote"]]]
    lo, hi = np.floor(min(allx) * 20) / 20 - 0.02, np.ceil(max(allx) * 20) / 20 + 0.02
    for ax, k in zip(axes.flat, keys):
        f = fig_data[k]
        vs = [v for v in VARIANTS if v in f["stats"]]
        ys = np.arange(len(vs))[::-1]
        ax.axvline(f["vote"], color="#f47230", lw=1.2, zorder=1)
        for y, v in zip(ys, vs):
            ax.plot([lo, f["stats"][v]], [y, y], color="#e7e7e7", lw=0.8, zorder=0)
            ax.scatter([f["stats"][v]], [y], s=26, color="#257de0" if v != "full" else "#191919",
                       edgecolor="white", lw=1, zorder=3)
        ax.set_yticks(ys, [VNAME[v] for v in vs], fontsize=7)
        ax.set_xlim(lo, hi)
        ax.set_title(f"{MNAME[k[0]]}\n{PNAME[k[1]].lower()}", fontsize=7.2, loc="left", pad=3, linespacing=1.15)
        ax.tick_params(axis="x", labelsize=7)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{100*x:.0f}"))
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
    for ax in axes.flat[len(keys):]:
        ax.axis("off")
    handles = [Line2D([], [], color="#f47230", lw=1.2, label="Round-1 vote"),
               Line2D([], [], marker="o", ls="", color="#191919", markersize=5, label="Frozen moderator prompt"),
               Line2D([], [], marker="o", ls="", color="#257de0", markersize=5, label="One component changed")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=6.5, handletextpad=0.3,
               columnspacing=0.8)
    fig.supxlabel("Accuracy (%)", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.6, w_pad=0.4)
    for ext in ["pdf", "png"]:
        fig.savefig(ROOT / f"paper_pe/figs/fig_variants.{ext}", dpi=300)
    print("wrote paper_pe/figs/fig_variants")
