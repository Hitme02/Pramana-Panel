"""Render every moderator call of the prompt-component study into one jobs file (no model calls).

Each job re-judges a logged ROUND-1 panel transcript (members answered blind) with one moderator
prompt variant (src/pramana_panel/judge_variants.py, prompts/pe1). The members' replies, the packet
and the automatic checks are exactly what the original moderator saw in round 1.

    PYTHONPATH=src .venv/bin/python scripts/pe_paper/build_judge_jobs.py [--check-cache cache/colab_llm_cache.sqlite]

Checks before writing: (1) the pe1 turn template renders byte-identically to the v1 turn for every
transcript; (2) optionally, the v1 round-1 prompt rebuilt from the logs hits the original run's
cache (same request hash), which proves the rebuilt prompts are the ones the moderator saw.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from itertools import zip_longest
from pathlib import Path

from pramana_panel.conditions import get_condition
from pramana_panel.data import read_items
from pramana_panel.graph import _view, citation_flags
from pramana_panel.judge_variants import VARIANTS
from pramana_panel.prompts import PromptBook
from pramana_panel.results import read_predictions

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/pe_paper/judge_jobs.jsonl.gz"
SLUG = {"qwen": "qwen2.5-14b-8k", "llama": "llama3.1-8b-8k"}
CONFIG = {"qwen": "configs/default.toml", "llama": "configs/llama.toml", "qwen32b": "configs/qwen32b.toml",
          "gemma31b": "configs/gemma31b.toml"}
TASKS = dict(line.split(": ", 1) for line in (ROOT / "prompts/pe1/tasks.txt").read_text().splitlines())
ALL = list(VARIANTS)

# (phase, judge, transcripts, panels, variants, item window[, samples]) in priority order. Sample 1 is the
# original call; samples 2, 3, ... repeat it with their own nonce, hence their own seed.
PHASES = [
    # the largest logged gaps first: Llama's moderator on the evidence-type panel (-13.5 vs the vote),
    # then Qwen's on the role-free panel (-10.0); each phase interleaves the datasets, so a run cut short
    # by the time budget still has every variant on the same, dataset-balanced claims
    ("llama-pramana", "llama", "llama", ["pramana"], ALL, "first100"),
    ("qwen-generic", "qwen", "qwen", ["generic"], ALL, "first100"),
    ("llama-generic", "llama", "llama", ["generic"], ALL, "first100"),
    ("qwen-pramana", "qwen", "qwen", ["pramana"], ALL, "first100"),
    ("cross", "qwen", "llama", ["pramana", "generic"], ["full"], "first100"),
    ("cross", "llama", "qwen", ["pramana", "generic"], ["full"], "first100"),
    # a larger moderator (needs a 40 GB+ GPU): the frozen prompt and the three-sentence one
    ("big", "qwen32b", "llama", ["pramana", "generic"], ["full", "min"], "first100"),
    ("big", "qwen32b", "qwen", ["pramana", "generic"], ["full", "min"], "first100"),
    ("expertise", "llama", "llama", ["expertise"], ALL, "first100"),
    ("expertise", "qwen", "qwen", ["expertise"], ALL, "first100"),
    ("qwen-rep", "qwen", "qwen", ["pramana", "generic"], ALL, "101-170"),
    # Llama's moderator agrees poorly with itself, so two more samples of FULL and MINIMAL
    ("llama-resample", "llama", "llama", ["pramana", "generic"], ["full", "min"], "first100", (2, 3)),
    # a larger open model (Gemma 4 31B) as moderator, through Google's API, where it is free of charge
    ("gemma", "gemma31b", "llama", ["pramana", "generic"], ["full", "min"], "first100"),
    ("gemma", "gemma31b", "qwen", ["pramana", "generic"], ["full", "min"], "first100"),
]


def window(d: str, which: str) -> list[str]:
    ids = [i.id for i in read_items(ROOT / f"data/processed/{d}.jsonl") if i.split == "test"]
    if d == "iks":
        return ids if which == "first100" else []
    return ids[:100] if which == "first100" else ids[100:170]


def tally(positions) -> str:
    c = Counter(p.verdict for p in positions)
    return "\n".join(f"- {v}: {c.get(v, 0)}" for v in ["SUPPORT", "REFUTE", "MIXED", "SILENT"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-cache", help="an original run's LLM cache, to confirm the rebuilt v1 prompts")
    args = ap.parse_args()
    v1, pe = PromptBook("v1"), PromptBook("pe1")
    items = {d: {i.id: i for i in read_items(ROOT / f"data/processed/{d}.jsonl")}
             for d in ["scifact", "averitec", "iks"]}
    transcripts = {}  # (model, panel, item) -> rendered pieces
    for model, slug in SLUG.items():
        for panel in ["pramana", "generic", "expertise"]:
            cond = get_condition(panel)
            order = [m.name for m in cond.members]
            display = {m.name: m.display for m in cond.members}
            for d in items:
                preds = {p.item_id: p for p in read_predictions(ROOT / f"runs/{slug}/{d}/{panel}")}
                for which in ["first100", "101-170"]:
                    for iid in window(d, which):
                        if iid not in preds:
                            continue
                        p, item = preds[iid], items[d][iid]
                        current = sorted([x for x in p.positions if x.round == 1], key=lambda x: order.index(x.member))
                        flags = citation_flags(item, current, display)
                        views = [{**_view(x, display), "previous": None} for x in current]
                        kw = dict(item=item, round=1, max_rounds=3, positions=views, flags=flags)
                        turn_v1 = v1.render("judge_turn.md.j2", **kw)
                        turn_pe = pe.render("judge_turn.md.j2", **kw, tally="", task=TASKS["full"])
                        if turn_pe != turn_v1:
                            raise SystemExit(f"pe1 turn differs from v1 for {model}/{panel}/{iid}")
                        transcripts[(model, panel, iid)] = dict(dataset=d, window=which, kw=kw,
                                                                tally=tally(current), logged=p.judges[0])

    if args.check_cache:
        check_against_cache(Path(args.check_cache), v1, transcripts)

    jobs, seen = [], set()
    for phase, judge, src, panels, variants, which, *rest in PHASES:
        samples = rest[0] if rest else (1,)
        per_dataset = []
        for d in items:
            per_dataset.append([iid for iid in window(d, which)])
        order = [x for trio in zip_longest(*per_dataset) for x in trio if x]  # datasets interleaved
        for iid in order:
            for panel in panels:
                t = transcripts.get((src, panel, iid))
                if t is None:
                    continue
                for v in variants:
                    sys_t, task, add_tally, schema = VARIANTS[v]
                    system = pe.render(sys_t)
                    user = pe.render("judge_turn.md.j2", **t["kw"], tally=t["tally"] if add_tally else "",
                                     task=TASKS[task])
                    for k in samples:
                        suffix = "" if k == 1 else f"|s{k}"
                        job_id = f"{judge}|{src}|{panel}|{iid}|{v}{suffix}"
                        if job_id in seen:
                            continue
                        seen.add(job_id)
                        jobs.append(dict(id=job_id, phase=phase, judge=judge, config=CONFIG[judge], transcripts=src,
                                         dataset=t["dataset"], window=which, panel=panel, item=iid, variant=v,
                                         sample=k, schema=schema.__name__,
                                         nonce=f"pe1/{v}/{panel}/judge/r1" + ("" if k == 1 else f"/s{k}"),
                                         system=system, user=user))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT, "wt") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()[:12]
    print(f"wrote {len(jobs)} jobs to {OUT.relative_to(ROOT)} (sha256 {sha})")
    for (ph, jd), n in Counter((j["phase"], j["judge"]) for j in jobs).items():
        print(f"  {ph:11} judge {jd:8} {n:5d} calls")
    print("prompt hashes:", json.dumps(pe.hashes()))


def check_against_cache(path: Path, v1: PromptBook, transcripts: dict) -> None:
    """Rebuild the v1 round-1 request and look its hash up in an original run's cache."""
    from pramana_panel.config import load_config
    from pramana_panel.llm import LLM, Cache
    from pramana_panel.schemas import JudgeOutput

    class Miss(Exception):
        pass

    class NoServer:
        class chat:
            class completions:
                @staticmethod
                def create(**kw):
                    raise Miss()

    llm = LLM(load_config(ROOT / CONFIG["qwen"]).model, Cache(path))
    llm._client = NoServer
    hit = miss = same = 0
    for (model, panel, iid), t in transcripts.items():
        if model != "qwen" or t["dataset"] != "iks":
            continue
        system = v1.render("judge.md.j2")
        user = v1.render("judge_turn.md.j2", **t["kw"])
        try:
            r = llm.complete(system, user, JudgeOutput, nonce=f"{panel}/judge/r1")
        except Miss:
            miss += 1
            continue
        hit += 1
        if r.parsed is not None and r.parsed.decision == t["logged"].decision and r.parsed.verdict == t["logged"].verdict:
            same += 1
    print(f"cache check (qwen, IKS): {hit} rebuilt round-1 prompts found in {path.name}, {miss} not found; "
          f"{same} of the hits give the logged round-1 decision")


if __name__ == "__main__":
    main()
