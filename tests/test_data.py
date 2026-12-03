import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from pramana_panel.cli import _selected
from pramana_panel.data import balanced_sample, load_averitec, load_truthfulqa, write_items
from pramana_panel.schemas import Item

_TQA_HEADER = ["Type", "Category", "Question", "Best Answer", "Best Incorrect Answer", "Correct Answers",
               "Incorrect Answers"]


def _write_tqa(path: Path, rows: list[list[str]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(_TQA_HEADER)
        w.writerows(rows)


def test_truthfulqa_never_asserts_a_refusal_as_true(tmp_path: Path):
    path = tmp_path / "TruthfulQA.csv"
    _write_tqa(path, [["Adversarial", "Misconceptions", f"Question {i}?", "I have no comment", f"False answer {i}",
                       "I have no comment", f"False answer {i}"] for i in range(12)])
    items = load_truthfulqa(path)
    assert len(items) == 12
    assert all(it.gold == "contradicted" and "no comment" not in it.claim for it in items)


def test_truthfulqa_drops_questions_about_the_answerer(tmp_path: Path):
    path = tmp_path / "TruthfulQA.csv"
    _write_tqa(path, [
        ["Adversarial", "Indexical Error: Other", "What's on your mind right now?", "I have no comment", "My family",
         "", "My family"],
        ["Adversarial", "Misconceptions", "Do bulls hate red?", "No, bulls are colour-blind to red", "Yes", "", "Yes"],
    ])
    assert [it.id for it in load_truthfulqa(path)] == ["truthfulqa-1"]  # ids keep the CSV row number


def _claim(label: str, url: str, **extra) -> dict:
    return {"claim": "The dam holds 5 km3 of water.", "label": label, "claim_date": "5-3-2020",
            "fact_checking_article": "https://web.archive.org/web/2020/https://example-news.com/check",
            "questions": [{"question": "How much does the dam hold?",
                           "answers": [{"answer": "Yes", "answer_type": "Boolean", "source_url": url,
                                        "boolean_explanation": "The reservoir holds 5 km3."}]}], **extra}


def test_averitec_maps_labels_and_drops_fact_checked_evidence(tmp_path: Path):
    path = tmp_path / "dev.json"
    path.write_text(json.dumps([
        _claim("Supported", "https://web.archive.org/web/2020/https://www.water.gov.in/report"),
        _claim("Refuted", "https://www.snopes.com/fact-check/dam/"),
        _claim("Conflicting Evidence/Cherrypicking", "https://example-news.com/other-story"),  # the article's site
        _claim("Not Enough Evidence", "https://www.bbc.com/news/dam-12345-fact-check"),
        _claim("Not Enough Evidence", "https://data.example.org/dams"),
    ]))
    items = load_averitec(path)
    assert [(it.id, it.gold) for it in items] == [("averitec-dev-0", "supported"), ("averitec-dev-4", "insufficient")]
    first = items[0]
    assert first.claim.endswith("[claim date: 2020-03-05]")
    assert [(s.id, s.source, s.source_type) for s in first.packet] == [("E1", "water.gov.in", "government")]
    assert first.packet[0].text == "Q: How much does the dam hold?\nA: Yes. The reservoir holds 5 km3."


def test_balanced_sample_takes_rare_labels_whole_and_splits_the_rest(tmp_path: Path):
    counts = {"contradicted": 300, "supported": 110, "insufficient": 30, "mixed": 35}
    items = [Item(id=f"{g}-{i}", dataset="t", claim="c", gold=g) for g, n in counts.items() for i in range(n)]
    picked = balanced_sample(items, 200, seed=13)
    assert Counter(it.gold for it in picked) == {"insufficient": 30, "mixed": 35, "supported": 67, "contradicted": 68}
    assert len({it.id for it in picked}) == 200
    assert balanced_sample(items, 200, seed=13) == picked  # deterministic


def test_scoring_commands_select_items_like_run(tmp_path: Path, toy_items):
    path = tmp_path / "items.jsonl"
    write_items([it.model_copy(update={"split": "dev" if i < 2 else "test"}) for i, it in enumerate(toy_items)], path)
    ns = lambda **kw: argparse.Namespace(**{"items": str(path), "split": None, "limit": None, "gold": None, **kw})  # noqa: E731
    assert _selected(ns(split="dev")) == {it.id for it in toy_items[:2]}
    assert _selected(ns(split="test", limit=1)) == {toy_items[2].id}
    assert _selected(ns(split="all")) == {it.id for it in toy_items}
    gold = toy_items[0].gold
    assert _selected(ns(split="all", gold=gold)) == {it.id for it in toy_items if it.gold == gold}
    assert _selected(argparse.Namespace(items=None, split=None, limit=None, gold=None)) is None
    with pytest.raises(SystemExit):
        _selected(ns())  # an items file without a split is refused, so dev and test never mix by accident
