"""Run one condition over a set of items, writing predictions, traces and run metadata.

runs/<model>/<dataset>/<condition>/
    meta.json                config, condition, prompt hashes
    predictions.jsonl        one Prediction per item (input to `pramana eval`)
    predictions.stale.jsonl  predictions made with earlier prompts, items or settings
    traces/<item>.jsonl      one event per line: positions, judge records, calls, final
Runs resume: items already in predictions.jsonl are skipped, unless the prediction's
fingerprint shows it was made with other prompts, item content or settings. Those are
moved to predictions.stale.jsonl and made again; calls whose prompts did not change
come from the cache.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from .baselines import run_cot, run_debate, run_self_consistency
from .conditions import Condition
from .config import Config
from .graph import run_panel
from .llm import LLM, Cache, Recorder
from .prompts import PromptBook
from .results import calls_per_item, read_predictions
from .results import repair_jsonl as _repair_jsonl
from .schemas import Item, Prediction


def run_dir(cfg: Config, dataset: str, condition: str) -> Path:
    return Path(cfg.runs_dir) / cfg.model_slug / dataset / condition


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def fingerprint(item: Item, cfg: Config, prompt_hashes: dict[str, str], sc_n: int | None = None,
                shares_round1: str = "") -> str:
    """What a prediction depends on: every prompt template, the item, and the settings that change replies."""
    m = cfg.model
    basis = {
        "prompts": prompt_hashes,
        "item": item.model_dump(mode="json"),
        "model": [m.name, m.temperature, m.max_tokens, m.seed, m.structured_output, m.parse_retries],
        "run": [cfg.max_rounds, cfg.debate_agents, cfg.debate_rounds, sc_n],
    }
    if shares_round1:  # only when set, so other conditions keep their fingerprints
        basis["shares_round1"] = shares_round1
    return hashlib.sha256(json.dumps(basis, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _drop_stale(out: Path, current: dict[str, str], dataset_ids: set[str] | None = None) -> tuple[set[str], int]:
    """Move out-of-date predictions to predictions.stale.jsonl.

    Out of date: an item in `current` whose fingerprint differs, or an item no longer in the
    dataset at all (`dataset_ids`, e.g. after a resample). Predictions for other items still in
    the dataset (the other split) are left alone. Returns the IDs done with the current
    fingerprint, and how many predictions were moved.
    """
    file = out / "predictions.jsonl"
    preds = read_predictions(file)
    stale = [p for p in preds if (p.item_id in current and p.fingerprint != current[p.item_id])
             or (dataset_ids is not None and p.item_id not in dataset_ids)]
    if stale:
        with (out / "predictions.stale.jsonl").open("a") as f:
            f.writelines(p.model_dump_json() + "\n" for p in stale)
        moved = {p.item_id for p in stale}
        tmp = file.with_name(file.name + ".tmp")
        tmp.write_text("".join(p.model_dump_json() + "\n" for p in preds if p.item_id not in moved))
        tmp.replace(file)  # a newer file, so the next save to Drive replaces the old one there
    return {p.item_id for p in preds if current.get(p.item_id) == p.fingerprint}, len(stale)


def predict(item: Item, condition: Condition, cfg: Config, llm: LLM, prompts: PromptBook,
            sc_n: int | None = None) -> tuple[Prediction, Recorder]:
    rec = Recorder(llm)
    if condition.kind == "panel":
        pred = run_panel(item, condition, rec, prompts, cfg.max_rounds)
    elif condition.kind == "cot":
        pred = run_cot(item, condition, rec, prompts)
    elif condition.kind == "self_consistency":
        pred = run_self_consistency(item, condition, rec, prompts, sc_n or cfg.sc_n)
    elif condition.kind == "debate":
        pred = run_debate(item, condition, rec, prompts, cfg.debate_agents, cfg.debate_rounds)
    else:
        raise ValueError(condition.kind)
    return pred, rec


def _trace_events(pred: Prediction, rec: Recorder) -> list[dict]:
    events = [{"event": "position", **p.model_dump()} for p in pred.positions]
    events += [{"event": "judge", **j.model_dump()} for j in pred.judges]
    events += [{"event": "sample", **s} for s in pred.samples]
    events += [{"event": "call", "nonce": c.nonce, "key": c.key, "cached": c.cached, "attempts": c.attempts,
                "prompt_tokens": c.prompt_tokens, "completion_tokens": c.completion_tokens, "error": c.error}
               for c in rec.calls]
    events.append({"event": "final", **pred.model_dump(exclude={"positions", "judges", "samples"})})
    return events


def run_condition(cfg: Config, condition: Condition, items: list[Item], dataset: str,
                  match_calls: dict[str, int] | None = None, progress: bool = True,
                  dataset_ids: set[str] | None = None) -> Path:
    """Run `items`; `dataset_ids` (every ID in the items file) lets the run drop predictions for
    items that are no longer in the dataset."""
    prompts = PromptBook(cfg.prompt_version)
    out = run_dir(cfg, dataset, condition.name)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps({
        "dataset": dataset,
        "condition": asdict(condition) | {"members": [m.name for m in condition.members]},
        "config": asdict(cfg),
        "prompt_version": prompts.version,
        "prompt_hashes": prompts.hashes(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, indent=2, ensure_ascii=False, default=str))

    if match_calls is not None:
        missing = [it.id for it in items if it.id not in match_calls]
        if missing:
            raise SystemExit(f"{len(missing)} items have no call count in the matched run, e.g. {missing[:3]}")

    def sc_n(item: Item) -> int | None:
        if condition.kind != "self_consistency":
            return None
        return match_calls[item.id] if match_calls is not None else cfg.sc_n

    hashes = prompts.hashes()
    current = {it.id: fingerprint(it, cfg, hashes, sc_n(it), condition.shares_round1) for it in items}
    _repair_jsonl(out / "predictions.jsonl")
    done, n_stale = _drop_stale(out, current, dataset_ids)
    todo = [it for it in items if it.id not in done]
    if progress and n_stale:
        print(f"{n_stale} predictions are out of date (changed prompts, items or settings, or items no longer "
              "in the dataset): moved to predictions.stale.jsonl; unchanged calls come from the cache", flush=True)
    if progress and len(todo) < len(items):
        print(f"resuming: {len(items) - len(todo)} items already done, {len(todo)} to run", flush=True)

    llm = LLM(cfg.model, Cache(cfg.cache_path))
    lock = threading.Lock()

    def one(item: Item) -> Prediction:
        pred, rec = predict(item, condition, cfg, llm, prompts, sc_n=sc_n(item))
        pred.fingerprint = current[item.id]
        trace = "\n".join(json.dumps(e, ensure_ascii=False) for e in _trace_events(pred, rec)) + "\n"
        with lock:
            (out / "traces" / f"{_safe(item.id)}.jsonl").write_text(trace)
            with (out / "predictions.jsonl").open("a") as f:
                f.write(pred.model_dump_json() + "\n")
        return pred

    with ThreadPoolExecutor(max_workers=cfg.concurrency) as pool:
        futures = [pool.submit(one, it) for it in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            pred = fut.result()
            if progress:
                mark = "ok " if pred.correct else "-- "
                print(f"[{i}/{len(todo)}] {mark}{pred.item_id}: {pred.label} ({pred.confidence:.2f}), "
                      f"{pred.n_calls} calls, {pred.errors} errors", flush=True)
    return out
