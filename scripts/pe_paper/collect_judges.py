"""Read the moderator replies back from the cache (never calls a model) and summarise them.

    PYTHONPATH=src python scripts/pe_paper/collect_judges.py --cache cache/pe_judge_cache.sqlite \
        [--out results/pe_paper/judge_results.jsonl]

A reply that does not parse after the retry falls back to the round-1 majority vote, as the panel's
own moderator node does (graph.judge); such replies are counted and reported per variant.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from pramana_panel.config import load_config
from pramana_panel.data import read_items
from pramana_panel.judge_variants import SCHEMAS, defects, to_label
from pramana_panel.llm import LLM, Cache
from pramana_panel.schemas import VERDICT_TO_LABEL

ROOT = Path(__file__).resolve().parents[2]


class _Miss(Exception):
    pass


class _NoServer:
    class chat:
        class completions:
            @staticmethod
            def create(**kw):
                raise _Miss()


def gold_labels() -> dict[str, str]:
    gold = {}
    for d in ["scifact", "averitec", "iks"]:
        for it in read_items(ROOT / f"data/processed/{d}.jsonl"):
            gold[it.id] = it.gold
    human = ROOT / "results/iks_labels/iks_gold_human.csv"
    if human.exists():  # the IKS labels used in the papers: two annotators, adjudicated
        for r in csv.DictReader(open(human)):
            gold[r["claim_id"]] = r["label"]
    return gold


def majority_from_user(user: str) -> str:
    """Round-1 majority of non-silent members, read from the rendered turn (fallback only)."""
    votes = Counter(line.split("verdict: ")[1].split(" ")[0] for line in user.splitlines()
                    if line.startswith("- verdict: "))
    votes.pop("SILENT", None)
    ranked = votes.most_common()
    if not ranked or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        return "insufficient"
    return VERDICT_TO_LABEL[ranked[0][0]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(ROOT / "results/pe_paper/judge_jobs.jsonl.gz"))
    ap.add_argument("--cache", default=str(ROOT / "cache/pe_judge_cache.sqlite"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    with gzip.open(args.jobs, "rt") as f:
        jobs = [json.loads(line) for line in f]
    cache = Cache(args.cache)
    llms = {}
    gold = gold_labels()
    rows = []
    for j in jobs:
        if j["config"] not in llms:
            llm = LLM(load_config(ROOT / j["config"]).model, cache)
            llm._client = _NoServer
            llms[j["config"]] = llm
        try:
            r = llms[j["config"]].complete(j["system"], j["user"], SCHEMAS[j["schema"]], nonce=j["nonce"])
        except _Miss:
            continue  # not run yet
        if r.parsed is None:
            label, decision, conf, defs, err = majority_from_user(j["user"]), "fallback", 0.5, [], r.error
        else:
            (label, decision), conf, defs, err = to_label(r.parsed), r.parsed.confidence, defects(r.parsed), None
        rows.append({k: j[k] for k in ("id", "phase", "judge", "transcripts", "dataset", "window", "panel", "item",
                                       "variant")}
                    | dict(sample=j.get("sample", 1), gold=gold[j["item"]], label=label, decision=decision, conf=conf, defects=defs, error=err,
                           tokens=r.prompt_tokens + r.completion_tokens, attempts=r.attempts))
    if args.out:
        Path(args.out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    print(f"{len(rows)} of {len(jobs)} jobs have replies in {Path(args.cache).name}\n")

    groups = defaultdict(list)
    for x in rows:
        groups[(x["judge"], x["transcripts"], x["panel"], x["window"], x["variant"], x["sample"])].append(x)
    order = ["full", "novote", "tally", "notax", "plain", "min"]
    print(f"{'judge':8} {'members':8} {'panel':10} {'items':8} {'variant':7} {'n':>4} {'acc':>6} {'abstain':>7} "
          f"{'unparsed':>8}")
    for key in sorted(groups, key=lambda k: (k[0], k[1], k[2], k[3], order.index(k[4]), k[5])):
        xs = groups[key]
        v = key[4] if key[5] == 1 else f"{key[4]}#{key[5]}"
        acc = sum(x["label"] == x["gold"] for x in xs) / len(xs)
        ab = sum(x["label"] == "insufficient" for x in xs) / len(xs)
        bad = sum(x["error"] is not None for x in xs)
        print(f"{key[0]:8} {key[1]:8} {key[2]:10} {key[3]:8} {v:7} {len(xs):4d} {acc:6.3f} {ab:7.3f} {bad:8d}")


if __name__ == "__main__":
    main()
