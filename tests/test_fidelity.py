import csv
import json
from pathlib import Path

from pramana_panel.data import write_items
from pramana_panel.fidelity import apta_bias, classify_run, export_handcheck, fidelity_summary, justification_text
from pramana_panel.schemas import Item, Position, Prediction, Snippet


def test_classify_run_resumes_without_touching_existing_rows(tmp_path: Path, fake_llm, prompts):
    def pred(i):
        pos = Position(member="anumana", role="anumana", round=1, verdict="SUPPORT", confidence=0.7,
                       output={"basis": f"Smoke at site {i}, so fire."})
        return Prediction(item_id=f"i{i}", dataset="t", condition="pramana", gold="supported", label="supported",
                          confidence=0.7, positions=[pos])

    (tmp_path / "predictions.jsonl").write_text("".join(pred(i).model_dump_json() + "\n" for i in range(4)))
    out = tmp_path / "fidelity_test.jsonl"
    classify_run(tmp_path, fake_llm, prompts, ids={"i0", "i1"}, out=out)
    first = out.read_text()
    classify_run(tmp_path, fake_llm, prompts, ids={"i0", "i1", "i2", "i3"}, out=out)
    assert out.read_text().startswith(first)
    assert [json.loads(line)["item_id"] for line in out.read_text().splitlines()] == ["i0", "i1", "i2", "i3"]
    assert sum(fidelity_summary(out, {"i0", "i1"})["distribution"]["anumana"].values()) == 2


def test_apta_bias_by_source_type_and_gold(tmp_path: Path):
    item = Item(id="i1", dataset="t", claim="c", gold="supported", packet=[
        Snippet(id="S1", text="a", source_type="classical_text"),
        Snippet(id="S2", text="b", source_type="peer_reviewed"),
    ])
    write_items([item], tmp_path / "items.jsonl")
    ratings = [{"snippet_ids": ["S1"], "apta": False}, {"snippet_ids": ["S2"], "apta": True}]
    sabda = Position(member="sabda", role="sabda", round=1, verdict="SUPPORT", confidence=0.7,
                     output={"source_ratings": ratings})
    pred = Prediction(item_id="i1", dataset="t", condition="pramana", gold="supported", label="supported",
                      confidence=0.7, positions=[sabda])
    (tmp_path / "predictions.jsonl").write_text(pred.model_dump_json() + "\n")
    table = apta_bias(tmp_path, tmp_path / "items.jsonl")
    assert table["classical_text"]["supported"] == {"apta_rate": 0.0, "n": 1}
    assert table["peer_reviewed"]["supported"] == {"apta_rate": 1.0, "n": 1}


def test_justification_text_omits_role_structure():
    text = justification_text({"basis": "Smoke implies fire.", "background_premises": ["smoke needs fire"],
                               "avayava": {"hetu": "smoke"}, "revision_reason": None})
    assert "Smoke implies fire." in text and "smoke needs fire" in text and "hetu" not in text


def test_handcheck_sheet_is_blind_to_role_and_classifier(tmp_path: Path):
    rows = [{"item_id": f"x-{i}", "member": "pratyaksa", "role": "pratyaksa", "round": 1, "verdict": "SUPPORT",
             "text": f"Observed {i}.", "classified": "pratyaksa"} for i in range(5)]
    path = tmp_path / "fidelity_test.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    sheet = export_handcheck(path, n=3)
    assert "pratyaksa" not in sheet.read_text()
    header, *body = list(csv.reader(sheet.open()))
    assert header == ["row", "item_id", "round", "text", "hand_label_a", "hand_label_b"] and len(body) == 3
    key = list(csv.DictReader(sheet.with_name("fidelity_handcheck_key.csv").open()))
    assert [k["member"] for k in key] == ["pratyaksa"] * 3 and key[0]["classified"] == "pratyaksa"
