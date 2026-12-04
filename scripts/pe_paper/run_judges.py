"""Send the moderator jobs to the model server (Colab). Every reply lands in the SQLite cache,
which is all the analysis needs: re-running is free for finished jobs, so it resumes anywhere.

    PYTHONPATH=src python scripts/pe_paper/run_judges.py --judge llama --phase llama-pramana llama-generic \
        --cache cache/pe_judge_cache.sqlite --concurrency 16 [--limit 32]
"""
from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace

from openai import APIConnectionError, InternalServerError, RateLimitError

from pramana_panel.config import load_config
from pramana_panel.judge_variants import SCHEMAS, to_label
from pramana_panel.llm import LLM, Cache

ROOT = Path(__file__).resolve().parents[2]


def load_jobs(path: Path, judge: str, phases: list[str]) -> list[dict]:
    with gzip.open(path, "rt") as f:
        jobs = [json.loads(line) for line in f]
    return [j for j in jobs if j["judge"] == judge and j["phase"] in phases]


class _Miss(Exception):
    pass


class _NoServer:
    class chat:
        class completions:
            @staticmethod
            def create(**kw):
                raise _Miss()


# Hosted models this script may call -> worst-case price, USD per million (input, output) tokens. Google lists
# Gemma 4 as free of charge and gives no paid price; the meter assumes the highest price other hosts ask.
HOSTED = {"gemma-4-31b-it": (0.20, 0.40)}
INR_PER_USD = 100 * 1.18  # a pessimistic exchange rate, plus 18% GST


class HostedClient:
    """Google's OpenAI-compatible endpoint, with a spending stop. It rejects a seed, and has per-minute limits, so
    a refused call waits and tries again. `spent` starts from the calls already in the cache."""

    def __init__(self, llm: LLM, max_inr: float):
        self._create = llm._client.with_options(max_retries=0).chat.completions.create
        self.chat, self.quotas, self.max_inr = SimpleNamespace(completions=SimpleNamespace(create=self.create)), [], max_inr
        self.price, self.lock = HOSTED[llm.cfg.name], threading.Lock()  # KeyError: not an allowed model
        pt, ct = llm.cache._db.execute("SELECT COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0) "
                                       "FROM calls WHERE model = ?", (llm.cfg.name,)).fetchone()
        self.spent = self.cost(pt, ct)

    def cost(self, pt: int, ct: int) -> float:
        return (pt * self.price[0] + ct * self.price[1]) / 1e6 * INR_PER_USD

    def over_budget(self) -> bool:
        return self.spent >= self.max_inr

    def create(self, **request):
        request.pop("seed", None)
        error = None
        for attempt in range(12):
            if self.over_budget():
                raise RuntimeError("spending stop reached")
            try:
                resp = self._create(**request)
                with self.lock:
                    self.spent += self.cost(resp.usage.prompt_tokens, resp.usage.total_tokens - resp.usage.prompt_tokens)
                if resp.choices and resp.choices[0].message.content:
                    return resp
                error = "empty reply"
            except (RateLimitError, InternalServerError, APIConnectionError) as e:
                error = e
                quota = re.findall(r"'quotaId': '([^']+)'|'quotaValue': '([^']+)'", str(e))
                if quota and quota not in self.quotas:
                    self.quotas.append(quota)
                    print("[quota]", " ".join(a or b for a, b in quota), flush=True)
                if "PerDay" in str(e):  # the daily quota: waiting will not help, a later run resumes
                    raise
            time.sleep(min(60, 4 * 1.6**attempt) * random.uniform(0.7, 1.3))
        raise RuntimeError(f"gave up after 12 tries: {str(error)[:200]}")


def count_missing(llm: LLM, jobs: list[dict]) -> int:
    """Jobs whose reply is not in the cache yet, found without contacting any server."""
    llm._client, missing = _NoServer, 0
    for j in jobs:
        try:
            llm.complete(j["system"], j["user"], SCHEMAS[j["schema"]], nonce=j["nonce"])
        except _Miss:
            missing += 1
    return missing


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", default=str(ROOT / "results/pe_paper/judge_jobs.jsonl.gz"))
    ap.add_argument("--judge", required=True, choices=["qwen", "llama", "qwen32b", "gemma31b"])
    ap.add_argument("--phase", nargs="+", required=True)
    ap.add_argument("--cache", default=str(ROOT / "cache/pe_judge_cache.sqlite"))
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N jobs (health check / timing)")
    ap.add_argument("--deadline", type=float, default=0, help="unix time after which no new call starts")
    ap.add_argument("--max-inr", type=float, default=0, help="hosted models only: stop at this worst-case spend")
    ap.add_argument("--count-missing", action="store_true",
                    help="only print how many of these jobs have no cached reply yet (no model call, no server)")
    args = ap.parse_args()

    jobs = load_jobs(Path(args.jobs), args.judge, args.phase)
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        print("no jobs for", args.judge, args.phase)
        return 0
    llm, hosted = LLM(load_config(ROOT / jobs[0]["config"]).model, Cache(args.cache)), None
    if args.count_missing:
        print(f"MISSING {count_missing(llm, jobs)} of {len(jobs)}")
        return 0
    if "googleapis.com" in (llm.cfg.base_url or ""):
        hosted = llm._client = HostedClient(llm, args.max_inr)
        first = {}  # claim by claim over all panels, so a run that stops early is still balanced
        for j in jobs:
            first.setdefault(j["item"], len(first))
        jobs.sort(key=lambda j: first[j["item"]])
        print(f"spending stop at Rs {args.max_inr:.0f}; worst case so far Rs {hosted.spent:.1f}")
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
                if (args.deadline and time.time() > args.deadline) or (hosted and hosted.over_budget()):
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
    if hosted:
        print(f"worst-case spend so far Rs {hosted.spent:.1f} (Rs 0 if Google does not bill Gemma)", flush=True)
    if out_of_time:
        print(f"time or spending limit reached: {done} of {len(jobs)} jobs done; the rest can run in a later session", flush=True)
    el = time.time() - t0
    print(f"finished {done} jobs in {el / 60:.1f} min ({fresh} new calls, {fresh / el if el else 0:.2f}/s); "
          f"unparsed or failed {errors}; labels {labels}", flush=True)
    print(f"TIMING judge={args.judge} new={fresh} seconds={el:.1f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
