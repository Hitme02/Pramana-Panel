"""Export the logged runs to one flat JSON for offline analysis (no model calls)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(ROOT / "src"))

from pramana_panel.data import read_items  # noqa: E402
from pramana_panel.results import read_predictions  # noqa: E402

RUNS = {"qwen2.5-14b-8k": (0, 170), "llama3.1-8b-8k": (0, 100)}
DATASETS = ["scifact", "averitec", "iks"]
CONDS = ["pramana", "expertise", "expertise-indep", "generic", "cot", "sc", "debate",
         "pramana-minus-pratyaksa", "pramana-minus-anumana", "pramana-minus-upamana", "pramana-minus-sabda",
         "pramana-majority"]
human = {r["claim_id"]: r["label"] for r in csv.DictReader(open(ROOT / "results/iks_labels/iks_gold_human.csv"))}

out = []
for slug, (a, b) in RUNS.items():
    for d in DATASETS:
        items = [i for i in read_items(ROOT / f"data/processed/{d}.jsonl") if i.split == "test"]
        order = {i.id: k for k, i in enumerate(items)}
        ids = {i.id for i in (items if d == "iks" else items[a:b])}
        for c in CONDS:
            run = ROOT / f"runs/{slug}/{d}/{c}"
            if not (run / "predictions.jsonl").exists():
                continue
            for p in read_predictions(run):
                if p.item_id not in ids:
                    continue
                gold = human.get(p.item_id, p.gold) if d == "iks" else p.gold
                out.append(dict(
                    model=slug, dataset=d, cond=c, item=p.item_id, idx=order[p.item_id], gold=gold,
                    label=p.label, conf=p.confidence, rounds=p.rounds, stop=p.stop_reason,
                    tokens=p.prompt_tokens + p.completion_tokens, calls=p.n_calls,
                    positions=[dict(m=x.member, role=x.role, r=x.round, v=x.verdict, c=x.confidence,
                                    ev=len(x.evidence_ids), err=bool(x.error), over=x.overruled)
                               for x in p.positions],
                    judges=[dict(r=j.round, mode=j.mode, dec=j.decision, v=j.verdict, c=j.confidence,
                                 defects=[k.get("defect") for k in (j.output or {}).get("conflicts", [])])
                            for j in p.judges],
                    samples=[s.get("label") for s in p.samples] if p.samples else [],
                ))
OUT.write_text(json.dumps(out))
print(len(out), "records")
