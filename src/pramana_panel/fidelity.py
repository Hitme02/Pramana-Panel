"""Mechanism checks on a finished panel run.

Role fidelity: a blind classifier (it is not told which member wrote the text) labels
each non-silent justification by pramāṇa type. Fidelity is the share whose label matches
the member's assigned pramāṇa. Validate the classifier against ~100 hand labels
(export_handcheck -> fill hand_label -> cohen_kappa) before trusting it.

Āpta bias: how often the Śabda member rates each source type as āpta, split by gold label.
Ratings are per source; each snippet inherits its source's rating and is counted once.
"""

from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .data import read_items
from .llm import LLM, Recorder
from .prompts import PromptBook
from .results import read_predictions
from .schemas import FidelityOutput, Item

ASSIGNED = {"pratyaksa", "anumana", "upamana", "sabda"}


def justification_text(output: dict) -> str:
    """The free text a member gave as grounds: basis, outside premises, reason for change."""
    parts = [output.get("basis", "")]
    if output.get("background_premises"):
        parts.append("Premises: " + "; ".join(output["background_premises"]))
    if output.get("revision_reason"):
        parts.append("Reason for change: " + output["revision_reason"])
    return "\n".join(p for p in parts if p)


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def classify_run(run: Path, llm: LLM, prompts: PromptBook, concurrency: int = 4,
                 ids: set[str] | None = None, out: Path | None = None) -> Path:
    """Classify the justifications of the run's items (only `ids`, if given); write them to `out`.
    Resumes: items already in `out` are kept as they are, and only new items are classified."""
    path = out or run / "fidelity.jsonl"
    kept = path.read_text() if path.exists() else ""
    if kept and not kept.endswith("\n"):
        kept += "\n"
    done = {r["item_id"] for r in _read_rows(path)}
    preds = [p for p in read_predictions(run) if (ids is None or p.item_id in ids) and p.item_id not in done]
    rows = [
        {"item_id": p.item_id, "member": pos.member, "role": pos.role, "round": pos.round,
         "verdict": pos.verdict, "text": justification_text(pos.output)}
        for p in preds for pos in p.positions if pos.verdict != "SILENT" and pos.output
    ]
    system = prompts.render("fidelity/system.md.j2")

    def label(row: dict) -> dict:
        r = Recorder(llm).complete(system, prompts.render("fidelity/user.md.j2", text=row["text"]),
                                   FidelityOutput, nonce="fidelity", temperature=0.0)
        out = r.parsed.model_dump() if r.parsed else {"primary": None, "secondary": [], "rationale": r.error}
        return {**row, "classified": out["primary"], "secondary": out["secondary"], "rationale": out["rationale"]}

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        labelled = list(pool.map(label, rows))
    if labelled or not path.exists():
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(kept + "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in labelled))
        tmp.replace(path)  # the existing rows stay byte for byte; new ones follow them
    return path


def fidelity_summary(path: Path, ids: set[str] | None = None) -> dict:
    """Classifier label counts by role, and fidelity overall and by role (only `ids`' rows, if given)."""
    rows = [r for r in _read_rows(path) if ids is None or r["item_id"] in ids]
    by_role: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        by_role[r["role"]][r["classified"]] += 1
    summary = {"distribution": {role: dict(c) for role, c in by_role.items()}}
    scored = [r for r in rows if r["role"] in ASSIGNED and r["classified"]]
    if scored:
        summary["fidelity"] = sum(r["classified"] == r["role"] for r in scored) / len(scored)
        summary["fidelity_by_role"] = {
            role: sum(r["classified"] == role for r in scored if r["role"] == role)
            / max(1, sum(r["role"] == role for r in scored))
            for role in sorted({r["role"] for r in scored})
        }
    return summary


def export_handcheck(path: Path, n: int = 100, seed: int = 0) -> Path:
    """A CSV sample for two annotators. The member (in a pramāṇa panel, its name is its role) and the
    classifier's label go only in the key, so the sheet is blind to both."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    sample = random.Random(seed).sample(rows, min(n, len(rows)))
    out = path.with_name("fidelity_handcheck.csv")
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "item_id", "round", "text", "hand_label_a", "hand_label_b"])
        for i, r in enumerate(sample):
            w.writerow([i, r["item_id"], r["round"], r["text"], "", ""])
    key = path.with_name("fidelity_handcheck_key.csv")
    with key.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "member", "role", "classified"])
        for i, r in enumerate(sample):
            w.writerow([i, r["member"], r["role"], r["classified"]])
    return out


def apta_bias(run: Path, items_path: Path, ids: set[str] | None = None) -> dict:
    """Share of snippets the Śabda member rated āpta, by source type and by gold label (round 1)."""
    items: dict[str, Item] = {it.id: it for it in read_items(items_path) if ids is None or it.id in ids}
    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for p in read_predictions(run):
        item = items.get(p.item_id)
        if item is None:
            continue
        types = {s.id: s.source_type for s in item.packet}
        for pos in p.positions:
            if pos.role != "sabda" or pos.round != 1:
                continue
            for r in pos.output.get("source_ratings", []):
                for sid in r.get("snippet_ids", []):
                    if sid in types:
                        c = counts[(types[sid], item.gold or "unlabelled")]
                        c[0] += bool(r.get("apta"))
                        c[1] += 1
    table: dict[str, dict] = defaultdict(dict)
    for (stype, gold), (apta, total) in sorted(counts.items()):
        table[stype][gold] = {"apta_rate": apta / total, "n": total}
    return dict(table)
