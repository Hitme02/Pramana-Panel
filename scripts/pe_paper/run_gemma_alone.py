"""Gemma 4 31B answering alone: the frozen single-answer baseline (prompts/v1/baselines/cot_*) on the 260 claims
its moderator runs used. It reads the same claims and evidence, but no members' answers.

    PYTHONPATH=src python scripts/pe_paper/run_gemma_alone.py --max-inr 126     # needs GEMINI_API_KEY
    PYTHONPATH=src python scripts/pe_paper/run_gemma_alone.py --check-cache cache/colab_llm_cache.sqlite

Replies are cached, so it resumes anywhere. Writes results/pe_paper/gemma_alone.jsonl.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest

from build_judge_jobs import ROOT, window
from collect_judges import _Miss, _NoServer, gold_labels
from run_judges import HostedClient

from pramana_panel.config import load_config
from pramana_panel.data import read_items
from pramana_panel.llm import LLM, Cache
from pramana_panel.prompts import PromptBook
from pramana_panel.schemas import LabelOutput

OUT = ROOT / "results/pe_paper/gemma_alone.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-inr", type=float, default=0, help="stop at this worst-case spend, counting earlier Gemma calls")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--check-cache", help="an original run's cache: confirm the rebuilt prompts are the ones it sent")
    args = ap.parse_args()
    v1, gold = PromptBook("v1"), gold_labels()
    items = {i.id: i for d in ["scifact", "averitec", "iks"] for i in read_items(ROOT / f"data/processed/{d}.jsonl")}
    ids = [x for t in zip_longest(*[window(d, "first100") for d in ["scifact", "averitec", "iks"]]) for x in t if x]
    system = v1.render("baselines/cot_system.md.j2")

    if args.check_cache:
        llm = LLM(load_config(ROOT / "configs/default.toml").model, Cache(args.check_cache))
        llm._client, hit = _NoServer, 0
        for i in ids:
            try:
                llm.complete(system, v1.render("baselines/cot_user.md.j2", item=items[i]), LabelOutput, nonce="cot")
                hit += 1
            except _Miss:
                pass
        print(f"rebuilt prompts found in the original run's cache: {hit} of {len(ids)}")
        return

    llm = LLM(load_config(ROOT / "configs/gemma31b.toml").model, Cache(ROOT / "cache/pe_judge_cache.sqlite"))
    hosted = llm._client = HostedClient(llm, args.max_inr)
    start = hosted.spent

    def one(i):
        try:
            r = llm.complete(system, v1.render("baselines/cot_user.md.j2", item=items[i]), LabelOutput, nonce="cot")
        except Exception as e:  # re-running retries it
            print(f"[error] {i}: {str(e)[:160]}", flush=True)
            return None
        # as in baselines.run_cot: an unparsed reply counts as 'insufficient'
        return dict(item=i, dataset=items[i].dataset, gold=gold[i], label=r.parsed.label if r.parsed else "insufficient",
                    conf=r.parsed.confidence if r.parsed else 0.0, error=r.error if r.parsed is None else None)

    with ThreadPoolExecutor(args.concurrency) as pool:
        rows = []
        for n, row in enumerate(pool.map(one, ids), 1):
            if row:
                rows.append(row)
            if n % 50 == 0:
                print(f"  {n}/{len(ids)}", flush=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"{len(rows)} of {len(ids)} claims answered; unparsed {sum(r['error'] is not None for r in rows)}; "
          f"labels {dict(Counter(r['label'] for r in rows))}; worst-case cost of this run Rs {hosted.spent - start:.1f}")


if __name__ == "__main__":
    main()
