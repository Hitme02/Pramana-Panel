"""Command-line entry point: `pramana <command> ...`. Run `pramana -h` for the list."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import data as D
from .conditions import CONDITIONS, ROLES, get_condition
from .config import load_config
from .fidelity import apta_bias, classify_run, export_handcheck, fidelity_summary
from .llm import LLM, Cache
from .metrics import summarize
from .prompts import PromptBook
from .runner import calls_per_item, read_predictions, run_condition
from .stats import cohen_kappa, mcnemar_exact, paired_bootstrap


def _fmt(v) -> str:
    if isinstance(v, float):
        return "  nan" if math.isnan(v) else f"{v:.3f}"
    return str(v)


# --- item selection ----------------------------------------------------------------


def _add_selection(s: argparse.ArgumentParser) -> None:
    s.add_argument("--items", help="items file: score only its items (a run folder also holds the other split)")
    s.add_argument("--split", choices=["dev", "test", "all"], help="with --items: which split to score")
    s.add_argument("--limit", type=int, help="with --items: the first N items of the split, as in `run --limit`")
    s.add_argument("--gold", choices=["supported", "contradicted", "mixed", "insufficient"],
                   help="with --items: then keep only items with this gold label (e.g. insufficient)")


def _selected(a) -> set[str] | None:
    """The item IDs that --items/--split/--limit choose, exactly as `run` chooses them, then --gold; None means all."""
    if not a.items:
        if a.split or a.limit or a.gold:
            raise SystemExit("--split, --limit and --gold need --items")
        return None
    if not a.split:
        raise SystemExit("with --items, say which split to score: --split dev, test or all")
    items = D.read_items(a.items)
    if a.split != "all":
        items = [it for it in items if it.split == a.split]
    if a.limit:
        items = items[: a.limit]
    return {it.id for it in items if not a.gold or it.gold == a.gold}


# --- data ------------------------------------------------------------------------


def cmd_data(a):
    if a.loader == "scifact":
        items = D.load_scifact(a.source, split=a.scifact_split)
    else:
        items = D.LOADERS[a.loader](a.source)
    pick = D.balanced_sample if a.balance else D.sample
    items = D.assign_splits(pick(items, a.n, a.seed), a.dev, a.seed)
    out = Path(a.out or f"data/processed/{a.loader}.jsonl")
    D.write_items(items, out)
    golds = {}
    for it in items:
        golds[it.gold] = golds.get(it.gold, 0) + 1
    print(f"wrote {len(items)} items to {out} (dev {sum(i.split == 'dev' for i in items)}); labels {golds}")


def cmd_agreement(a):
    items = D.load_iks(a.items)
    pairs = [(it.meta["labels"].get("annotator_1"), it.meta["labels"].get("annotator_2")) for it in items]
    pairs = [(x, y) for x, y in pairs if x and y]
    if not pairs:
        raise SystemExit("no items carry both annotator_1 and annotator_2 labels")
    xs, ys = zip(*pairs)
    disagreements = sum(x != y for x, y in pairs)
    print(f"{len(pairs)} doubly-annotated items, {disagreements} disagreements, "
          f"Cohen's kappa = {cohen_kappa(list(xs), list(ys)):.3f}")


# --- running ---------------------------------------------------------------------


def cmd_run(a):
    cfg = load_config(a.config)
    if a.concurrency:
        cfg = replace(cfg, concurrency=a.concurrency)
    cond = get_condition(a.condition)
    items = D.read_items(a.items)
    dataset_ids = {it.id for it in items}
    if a.split != "all":
        items = [it for it in items if it.split == a.split]
    if a.limit:
        items = items[: a.limit]
    if a.split in ("test", "all") and not a.allow_unfrozen:
        mismatched = PromptBook(cfg.prompt_version).frozen_mismatches()
        if mismatched is None:
            raise SystemExit("prompts are not frozen. Tune on --split dev, then run `pramana freeze`. "
                             "(--allow-unfrozen overrides, e.g. for smoke tests.)")
        if mismatched:
            raise SystemExit(f"prompts changed since the freeze: {', '.join(mismatched)}")
    match = calls_per_item(Path(a.match_calls)) if a.match_calls else None
    if match is not None and cond.kind != "self_consistency":
        raise SystemExit("--match-calls only applies to the sc condition")
    dataset = Path(a.items).stem
    print(f"{cond.name} on {len(items)} {dataset} items ({a.split}) with {cfg.model.name}")
    out = run_condition(cfg, cond, items, dataset, match_calls=match, dataset_ids=dataset_ids)
    print(f"done: {out}")


def cmd_conditions(a):
    for c in CONDITIONS.values():
        members = ", ".join(m.name for m in c.members)
        print(f"{c.name:24} {c.description}" + (f"  [{members}]" if members else ""))


# --- evaluation ------------------------------------------------------------------


def cmd_eval(a):
    rows, ids = [], _selected(a)
    for run in a.runs:
        preds = [p for p in read_predictions(Path(run)) if ids is None or p.item_id in ids]
        if not preds:
            print(f"(no predictions in {run})")
            continue
        m = summarize(preds)
        name = "metrics.json" if ids is None else f"metrics_{a.split}.json"
        (Path(run) / name).write_text(json.dumps(m, indent=2))
        rows.append((Path(run).name, m))
    if not rows:
        return
    keys = ["n", "accuracy", "macro_f1", "ece", "brier", "aurc", "abstain_precision", "abstain_recall",
            "mean_calls", "error_rate", "mean_phi_r1", "premature_consensus_rate", "right_to_wrong", "wrong_to_right"]
    width = max(len(name) for name, _ in rows) + 2
    print("".join(f"{k[:12]:>13}" for k in ["condition".ljust(width)] + keys))
    for name, m in rows:
        print(name.ljust(width) + "".join(f"{_fmt(m.get(k, float('nan'))):>13}" for k in keys))


def _paired(run_a: Path, run_b: Path, ids: set[str] | None = None):
    pa = {p.item_id: p for p in read_predictions(run_a)}
    pb = {p.item_id: p for p in read_predictions(run_b)}
    common = sorted(i for i in pa.keys() & pb.keys() if pa[i].gold is not None and (ids is None or i in ids))
    if not common:
        raise SystemExit("the two runs share no scored items")
    return [pa[i] for i in common], [pb[i] for i in common]


def cmd_compare(a):
    A, B = _paired(Path(a.run_a), Path(a.run_b), _selected(a))
    ca = np.array([p.correct for p in A], dtype=float)
    cb = np.array([p.correct for p in B], dtype=float)
    brier_a = (np.array([p.confidence for p in A]) - ca) ** 2
    brier_b = (np.array([p.confidence for p in B]) - cb) ** 2
    print(f"{len(A)} paired items: A = {a.run_a}\n{'':17}B = {a.run_b}")
    acc = paired_bootstrap(ca, cb, seed=a.seed)
    bri = paired_bootstrap(brier_a, brier_b, seed=a.seed)
    mc = mcnemar_exact(ca.astype(bool), cb.astype(bool))
    print(f"accuracy A-B  {acc['diff']:+.3f}  95% CI [{acc['ci95'][0]:+.3f}, {acc['ci95'][1]:+.3f}]  "
          f"bootstrap p={acc['p_two_sided']:.3f}")
    print(f"McNemar       only A right: {mc['only_a_correct']}, only B right: {mc['only_b_correct']}, "
          f"exact p={mc['p_value']:.4f}")
    print(f"Brier A-B     {bri['diff']:+.3f}  95% CI [{bri['ci95'][0]:+.3f}, {bri['ci95'][1]:+.3f}]  "
          "(negative favours A)")


def cmd_fidelity(a):
    cfg = load_config(a.config)
    run, ids = Path(a.run), _selected(a)
    path = run / ("fidelity.jsonl" if ids is None else f"fidelity_{a.split}.jsonl")
    if a.redo:
        path.unlink(missing_ok=True)
    path = classify_run(run, LLM(cfg.model, Cache(cfg.cache_path)), PromptBook(cfg.prompt_version),
                        a.concurrency or cfg.concurrency, ids=ids, out=path)  # only items not yet classified
    print(json.dumps(fidelity_summary(path, ids), indent=2))
    if a.handcheck:
        print(f"hand-check sheet: {export_handcheck(path, a.handcheck)}")


def cmd_handcheck(a):
    sheet = list(csv.DictReader(open(a.sheet, newline="")))
    key = {r["row"]: r for r in csv.DictReader(open(Path(a.sheet).with_name("fidelity_handcheck_key.csv")))}
    both = [r for r in sheet if r["hand_label_a"] and r["hand_label_b"]]
    if both:
        k = cohen_kappa([r["hand_label_a"] for r in both], [r["hand_label_b"] for r in both])
        print(f"annotator A vs B: kappa = {k:.3f} on {len(both)} rows")
    labelled = [r for r in sheet if r["hand_label_a"]]
    if labelled:
        k = cohen_kappa([r["hand_label_a"] for r in labelled], [key[r["row"]]["classified"] for r in labelled])
        print(f"annotator A vs classifier: kappa = {k:.3f} on {len(labelled)} rows")


def cmd_apta(a):
    if not a.items:
        raise SystemExit("apta needs --items (the gold labels and source types) and --split")
    table = apta_bias(Path(a.run), Path(a.items), ids=_selected(a))
    if not table:
        raise SystemExit("no Śabda source ratings found in this run")
    print(f"{'source type':16}{'gold label':16}{'apta rate':>10}{'n':>6}")
    for stype, by_gold in table.items():
        for gold, v in by_gold.items():
            print(f"{stype:16}{gold:16}{v['apta_rate']:>10.2f}{v['n']:>6}")


def cmd_trace(a):
    """Print one item's full exchange, with prompts and replies recovered from the cache."""
    cfg = load_config(a.config)
    cache = Cache(cfg.cache_path)
    path = Path(a.run) / "traces" / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', a.item_id)}.jsonl"
    for line in path.read_text().splitlines():
        e = json.loads(line)
        if e["event"] != "call":
            continue
        hit = cache.get(e["key"])
        print(f"\n{'=' * 80}\n{e['nonce']}  (attempts {e['attempts']}, error {e['error']})")
        if hit is None:
            print("(not in cache)")
            continue
        if a.prompts:
            for msg in hit["request"]["messages"][:2]:
                print(f"--- {msg['role']} ---\n{msg['content']}")
        print(f"--- reply ---\n{hit['text']}")
    final = json.loads(path.read_text().splitlines()[-1])
    print(f"\n{'=' * 80}\nfinal: {final['label']} ({final['confidence']:.2f}), gold {final['gold']}, "
          f"{final['rounds']} round(s), stop: {final['stop_reason']}")


# --- prompts ---------------------------------------------------------------------


def prompt_lengths(version: str = "v1") -> dict[str, float]:
    """Mean words per member system prompt, by condition family (rendered as in the main conditions)."""
    book = PromptBook(version)
    families = {"pramana": "pramana", "expertise": "expertise", "generic": "generic"}
    out = {}
    for family, cond_name in families.items():
        cond = CONDITIONS[cond_name]
        roles = {m.role for m in cond.members}
        words = [len(book.render(ROLES[r].prompt, allow_silent=True, independence=False).split()) for r in roles]
        out[family] = sum(words) / len(words)
    return out


def cmd_prompts(a):
    lengths = prompt_lengths(a.version)
    base = lengths["pramana"]
    for family, n in lengths.items():
        print(f"{family:10} {n:6.0f} words  ({(n - base) / base:+.0%} vs pramana)")


def cmd_freeze(a):
    print(f"froze {len(PromptBook(a.version).hashes())} templates -> {PromptBook(a.version).freeze()}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pramana", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("data", help="convert a raw dataset into items (with a fixed dev/test split)")
    s.add_argument("loader", choices=sorted(D.LOADERS))
    s.add_argument("source", help="raw file or directory (SciFact: the release's data/ directory)")
    s.add_argument("--out")
    s.add_argument("--n", type=int, help="sample this many items")
    s.add_argument("--balance", action="store_true", help="sample labels as evenly as the data allows")
    s.add_argument("--dev", type=int, default=30, help="items in the dev split")
    s.add_argument("--seed", type=int, default=13)
    s.add_argument("--scifact-split", default="dev", choices=["train", "dev"])
    s.set_defaults(fn=cmd_data)

    s = sub.add_parser("agreement", help="inter-annotator kappa for the IKS set")
    s.add_argument("items")
    s.set_defaults(fn=cmd_agreement)

    s = sub.add_parser("run", help="run one condition over items")
    s.add_argument("--config", default="configs/default.toml")
    s.add_argument("--items", required=True)
    s.add_argument("--condition", required=True)
    s.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    s.add_argument("--limit", type=int)
    s.add_argument("--match-calls", help="panel run directory whose per-item call counts set sc's n")
    s.add_argument("--allow-unfrozen", action="store_true")
    s.add_argument("--concurrency", type=int, help="items run at once (overrides the config)")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("conditions", help="list conditions")
    s.set_defaults(fn=cmd_conditions)

    s = sub.add_parser("eval", help="metrics table for one or more runs")
    s.add_argument("runs", nargs="+")
    _add_selection(s)
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("compare", help="paired bootstrap and McNemar between two runs")
    s.add_argument("run_a")
    s.add_argument("run_b")
    s.add_argument("--seed", type=int, default=0)
    _add_selection(s)
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("fidelity", help="blind pramāṇa-type classification of member justifications")
    s.add_argument("run")
    s.add_argument("--config", default="configs/default.toml")
    s.add_argument("--handcheck", type=int, default=0, help="export a hand-check sheet of this many rows")
    s.add_argument("--redo", action="store_true", help="discard the existing classifications and classify again")
    s.add_argument("--concurrency", type=int, help="classifications run at once (overrides the config)")
    _add_selection(s)
    s.set_defaults(fn=cmd_fidelity)

    s = sub.add_parser("handcheck", help="kappa for a filled-in fidelity hand-check sheet")
    s.add_argument("sheet")
    s.set_defaults(fn=cmd_handcheck)

    s = sub.add_parser("apta", help="Śabda āpta ratings by source type and gold label")
    s.add_argument("run")
    _add_selection(s)
    s.set_defaults(fn=cmd_apta)

    s = sub.add_parser("trace", help="print one item's exchange from the cache")
    s.add_argument("run")
    s.add_argument("item_id")
    s.add_argument("--config", default="configs/default.toml")
    s.add_argument("--prompts", action="store_true", help="also print the prompts")
    s.set_defaults(fn=cmd_trace)

    s = sub.add_parser("prompts", help="compare member prompt lengths across conditions")
    s.add_argument("--version", default="v1")
    s.set_defaults(fn=cmd_prompts)

    s = sub.add_parser("freeze", help="record prompt hashes; test-split runs require a matching freeze")
    s.add_argument("--version", default="v1")
    s.set_defaults(fn=cmd_freeze)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
