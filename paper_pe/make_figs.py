"""Figures for the second (prompt-engineering) paper, from the logged runs and, when present,
the moderator-variant replies. Every value is computed here from results/pe_paper/.

    uv run --with numpy --with matplotlib python paper_pe/make_figs.py
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_pe/figs"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666", "#e7e7e7"
V2L = {"SUPPORT": "supported", "REFUTE": "contradicted", "MIXED": "mixed", "SILENT": "insufficient"}
PANELS = [("pramana", "Evidence-type roles"), ("expertise", "Expert personas"),
          ("expertise-indep", "Experts, told not to conform"), ("generic", "No roles")]
MODELS = [("qwen2.5-14b-8k", "Qwen2.5-14B"), ("llama3.1-8b-8k", "Llama-3.1-8B")]
EVID = ["scifact", "averitec", "iks"]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0})

by = defaultdict(dict)
for r in json.load(open(ROOT / "results/pe_paper/logs.json")):
    if r["dataset"] == "iks" or r["idx"] < 100:
        by[(r["model"], r["dataset"], r["cond"])][r["item"]] = r


def r1(r):
    return [x for x in r["positions"] if x["r"] == 1]


def vote(pos):
    v = Counter(x["v"] for x in pos if x["v"] != "SILENT").most_common()
    if not v or (len(v) > 1 and v[0][1] == v[1][1]):
        return "insufficient"
    return V2L[v[0][0]]


def rows(m, c):
    return [r for d in EVID for r in by[(m, d, c)].values()]


def fig_gap():
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.55), sharex=True)
    for ax, (m, mname) in zip(axes, MODELS):
        ys = np.arange(len(PANELS))[::-1]
        for y, (c, cname) in zip(ys, PANELS):
            rs = rows(m, c)
            ceil = np.mean([any(V2L[x["v"]] == r["gold"] for x in r1(r)) for r in rs])
            mod = np.mean([r["label"] == r["gold"] for r in rs])
            vot = np.mean([vote(r1(r)) == r["gold"] for r in rs])
            ax.plot([min(mod, vot), ceil], [y, y], color=GRID, lw=2, zorder=1, solid_capstyle="round")
            ax.plot([mod, vot], [y, y], color=GRAY, lw=1.2, zorder=2)
            ax.scatter([ceil], [y], marker="|", s=90, color=INK2, lw=1.4, zorder=3)
            ax.scatter([mod], [y], marker="o", s=34, color=BLUE, edgecolor="white", lw=1.2, zorder=4)
            ax.scatter([vot], [y], marker="s", s=30, color=ORANGE, edgecolor="white", lw=1.2, zorder=4)
            lo, hi = (mod, vot) if mod < vot else (vot, mod)
            ax.annotate(f"{100*lo:.0f}", (lo, y), xytext=(-4, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=6.5, color=INK2)
            ax.annotate(f"{100*hi:.0f}", (hi, y), xytext=(4, 0), textcoords="offset points", ha="left",
                        va="center", fontsize=6.5, color=INK2)
        sc = np.mean([by[(m, d, "sc")][r["item"]]["label"] == r["gold"] for d in EVID
                      for r in by[(m, d, "pramana")].values()])
        ax.axvline(sc, color=INK2, lw=0.6, ls=(0, (2, 2)), zorder=0)
        ax.text(sc, len(PANELS) - 0.45, "self-consistency", fontsize=6.5, color=INK2, ha="center", va="bottom")
        ax.set_yticks(ys, [n for _, n in PANELS])
        ax.set_ylim(-0.6, len(PANELS) - 0.1)
        ax.set_title(mname, fontsize=8, loc="left", color=INK, pad=9)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
    axes[-1].set_xlim(0.38, 0.95)
    axes[-1].set_xticks(np.arange(0.4, 0.96, 0.1), [f"{int(round(100*x))}" for x in np.arange(0.4, 0.96, 0.1)])
    axes[-1].set_xlabel("Accuracy (%) on 260 claims")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=BLUE, markeredgecolor="white", markersize=6,
                      label="LLM moderator"),
               Line2D([], [], marker="s", ls="", color=ORANGE, markeredgecolor="white", markersize=5.5,
                      label="Round-1 vote"),
               Line2D([], [], marker="|", ls="", color=INK2, markersize=8, markeredgewidth=1.4,
                      label="Ceiling (any member right)")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=6.8, handletextpad=0.3,
               columnspacing=1.0, bbox_to_anchor=(0.56, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.8)
    fig.savefig(OUT / "fig_gap.pdf")
    fig.savefig(OUT / "fig_gap.png", dpi=300)
    print("wrote fig_gap")


if __name__ == "__main__":
    fig_gap()
