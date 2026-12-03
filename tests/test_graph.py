from pramana_panel.conditions import CONDITIONS
from pramana_panel.graph import citation_flags, majority_decision, run_panel, stop_reason
from pramana_panel.llm import Recorder
from pramana_panel.schemas import Position


def pos(member, rnd, verdict, conf=0.8, **kw):
    return Position(member=member, role=kw.pop("role", member), round=rnd, verdict=verdict, confidence=conf, **kw)


def test_stop_on_agreement_ignoring_silent():
    ps = [pos("a", 1, "SUPPORT"), pos("b", 1, "SILENT"), pos("c", 1, "SUPPORT")]
    assert stop_reason(ps, 1, 3) == "agreement"


def test_all_silent_counts_as_agreement():
    assert stop_reason([pos("a", 1, "SILENT"), pos("b", 1, "SILENT")], 1, 3) == "agreement"


def test_disagreement_continues_then_stops():
    r1 = [pos("a", 1, "SUPPORT"), pos("b", 1, "REFUTE")]
    assert stop_reason(r1, 1, 3) is None
    r2 = r1 + [pos("a", 2, "SUPPORT"), pos("b", 2, "REFUTE")]
    assert stop_reason(r2, 2, 3) == "no_change"
    r2_moved = r1 + [pos("a", 2, "REFUTE"), pos("b", 2, "SUPPORT")]
    assert stop_reason(r2_moved, 2, 3) is None
    assert stop_reason(r2_moved, 2, 2) == "max_rounds"


def test_mixed_is_a_verdict_not_agreement():
    assert stop_reason([pos("a", 1, "MIXED"), pos("b", 1, "SUPPORT")], 1, 3) is None
    assert stop_reason([pos("a", 1, "MIXED"), pos("b", 1, "MIXED"), pos("c", 1, "SILENT")], 1, 3) == "agreement"
    assert majority_decision([pos("a", 1, "MIXED", 0.6), pos("b", 1, "MIXED", 0.8), pos("c", 1, "REFUTE")]) == (
        "nirnaya", "mixed", 0.7)


def test_majority_decision():
    assert majority_decision([pos("a", 1, "SUPPORT", 0.9), pos("b", 1, "SUPPORT", 0.7), pos("c", 1, "REFUTE")]) == (
        "nirnaya", "supported", 0.8)
    assert majority_decision([pos("a", 1, "SUPPORT"), pos("b", 1, "REFUTE")])[0] == "samsaya"
    assert majority_decision([pos("a", 1, "SILENT")])[0] == "samsaya"


def test_citation_flags(toy_items):
    item = toy_items[0]
    ps = [
        pos("pratyaksa", 1, "SUPPORT", evidence_ids=["S1", "S9"], output={"observations": []}),
        pos("sabda", 1, "REFUTE", output={"source_ratings": [{"snippet_id": "S1", "apta": False}]}),
    ]
    flags = citation_flags(item, ps, {"pratyaksa": "P", "sabda": "S"})
    assert any("S9" in f for f in flags)
    assert any("without citing any observation" in f for f in flags)
    assert any("no source as āpta" in f for f in flags)


def test_pramana_panel_runs_end_to_end(fake_llm, prompts, toy_items):
    cond = CONDITIONS["pramana"]
    for item in toy_items:
        rec = Recorder(fake_llm)
        pred = run_panel(item, cond, rec, prompts, max_rounds=3)
        assert 1 <= pred.rounds <= 3
        assert pred.n_calls == pred.rounds * 5  # four members and the judge per round
        assert len(pred.positions) == pred.rounds * 4
        assert pred.label in ("supported", "contradicted", "mixed", "insufficient")
        assert pred.stop_reason in ("agreement", "no_change", "max_rounds")
        assert {p.role for p in pred.positions} == {"pratyaksa", "anumana", "upamana", "sabda"}
        assert pred.errors == 0, [p.error for p in pred.positions if p.error]


def test_majority_ablation_skips_judge_calls(fake_llm, prompts, toy_items):
    pred = run_panel(toy_items[1], CONDITIONS["pramana-majority"], Recorder(fake_llm), prompts)
    assert pred.n_calls == pred.rounds * 4
    assert all(j.mode == "majority" for j in pred.judges)


def test_leave_one_out_has_three_members(fake_llm, prompts, toy_items):
    pred = run_panel(toy_items[2], CONDITIONS["pramana-minus-sabda"], Recorder(fake_llm), prompts)
    assert {p.role for p in pred.positions} == {"pratyaksa", "anumana", "upamana"}


def test_generic_members_sample_independently(fake_llm, prompts, toy_items):
    pred = run_panel(toy_items[0], CONDITIONS["generic"], Recorder(fake_llm), prompts)
    r1 = [p.output for p in pred.positions if p.round == 1]
    assert len({str(o) for o in r1}) > 1, "identical prompts must still give independent samples"
