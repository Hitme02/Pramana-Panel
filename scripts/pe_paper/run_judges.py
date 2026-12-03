"""Send the moderator jobs to the model server (Colab). Every reply lands in the SQLite cache,
which is all the analysis needs: re-running is free for finished jobs, so it resumes anywhere.

    PYTHONPATH=src python scripts/pe_paper/run_judges.py --judge llama --phase llama-pramana llama-generic \
        --cache cache/pe_judge_cache.sqlite --concurrency 16 [--limit 32]
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from pramana_panel.config import load_config
from pramana_panel.judge_variants import SCHEMAS, to_label
from pramana_panel.llm import LLM, Cache

ROOT = Path(__file__).resolve().parents[2]


def load_jobs(path: Path, judge: str, phases: list[str]) -> list[dict]:
    with gzip.open(path, "rt") as f:
        jobs = [json.loads(line) for line in f]
    return [j for j in jobs if j["judge"] == judge and j["phase"] in phases]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(ROOT / "results/pe_paper/judge_jobs.jsonl.gz"))
    ap.add_argument("--judge", required=True, choices=["qwen", "llama", "qwen32b"])
    ap.add_argument("--phase", nargs="+", required=True)
    ap.add_argument("--cache", default=str(ROOT / "cache/pe_judge_cache.sqlite"))
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N jobs (health check / timing)")
    ap.add_argument("--deadline", type=float, default=0, help="unix time after which no new call starts")
    args = ap.parse_args()

    jobs = load_jobs(Path(args.jobs), args.judge, args.phase)
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        print("no jobs for", args.judge, args.phase)
        return 0
    llm = LLM(load_config(ROOT / jobs[0]["config"]).model, Cache(args.cache))
    print(f"{len(jobs)} jobs, judge {llm.cfg.name}, concurrency {args.concurrency}", flush=True)

    def one(j):
        r = llm.complete(j["system"], j["user"], SCHEMAS[j["schema"]], nonce=j["nonce"])
        return j, r

    t0, done, fresh, errors, labels = time.time(), 0, 0, 0, {}
    todo, inflight, out_of_time = iter(jobs), set(), False
    with ThreadPoolExecutor(args.concurrency) as pool:

        def top_up():
            nonlocal out_of_time
            while len(inflight) < 2 * args.concurrency:
                if args.deadline and time.time() > args.deadline:
                    out_of_time = True
                    return
                j = next(todo, None)
                if j is None:
                    return
                inflight.add(pool.submit(one, j))

        top_up()
        while inflight:
            finished, _ = wait(inflight, return_when=FIRST_COMPLETED)
            for fut in finished:
                inflight.discard(fut)
                try:
                    j, r = fut.result()
                except Exception as e:  # a server error on one call must not stop the run; re-running retries it
                    errors += 1
                    print(f"[error] {type(e).__name__}: {str(e)[:200]}", flush=True)
                    continue
                done += 1
                fresh += not r.cached
                if r.parsed is None:
                    errors += 1
                else:
                    lab, _ = to_label(r.parsed)
                    labels[lab] = labels.get(lab, 0) + 1
                if done % 100 == 0 or done == len(jobs):
                    el = time.time() - t0
                    rate = fresh / el if el and fresh else 0
                    left = (len(jobs) - done) / rate / 60 if rate else 0
                    print(f"  {done}/{len(jobs)} ({fresh} new, {rate:.2f} new calls/s, ~{left:.0f} min left; "
                          f"unparsed {errors})", flush=True)
            top_up()
    if out_of_time:
        print(f"time budget reached: {done} of {len(jobs)} jobs done; the rest can run in a later session", flush=True)
    el = time.time() - t0
    print(f"finished {done} jobs in {el / 60:.1f} min ({fresh} new calls, {fresh / el if el else 0:.2f}/s); "
          f"unparsed or failed {errors}; labels {labels}", flush=True)
    print(f"TIMING judge={args.judge} new={fresh} seconds={el:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
