"""The mechanical rules each member's reply must satisfy, checked with a validation context."""

import pytest
from pydantic import ValidationError

from pramana_panel.conditions import CONDITIONS
from pramana_panel.graph import run_panel
from pramana_panel.llm import LLM, Cache, ModelConfig, Recorder, describe_error, fake_reply
from pramana_panel.schemas import (AgentOutput, AnumanaOutput, PratyaksaOutput, SabdaOutput, UpamanaOutput,
                                   member_context)
import random

CTX = member_context(["S1", "S2", "S3"], allow_silent=True)


def rating(ids, ok=True):
    return {"snippet_ids": ids, "firsthand": ok, "sincere": ok, "competent": ok, "note": "n"}


def sabda(ratings, verdict="SUPPORT", ctx=CTX):
    return SabdaOutput.model_validate({"source_ratings": ratings, "basis": "b", "verdict": verdict,
                                       "confidence": 0.8 if verdict != "SILENT" else 0}, context=ctx)


def test_sabda_rates_each_source_once_covering_every_snippet():
    assert sabda([rating(["S1", "S2"]), rating(["S3"], ok=False)]).verdict == "SUPPORT"
    with pytest.raises(ValidationError, match="missing \\['S3'\\]"):
        sabda([rating(["S1", "S2"])])
    with pytest.raises(ValidationError, match="rated twice \\['S2'\\]"):
        sabda([rating(["S1", "S2"]), rating(["S2", "S3"])])
    with pytest.raises(ValidationError, match="not in packet \\['S9'\\]"):
        sabda([rating(["S1", "S2", "S3", "S9"])])


def test_sabda_verdict_needs_an_apta_source_unless_silent_is_disallowed():
    with pytest.raises(ValidationError, match="no source is rated āpta"):
        sabda([rating(["S1", "S2", "S3"], ok=False)])
    assert sabda([rating(["S1", "S2", "S3"], ok=False)], verdict="SILENT").verdict == "SILENT"
    no_silent = member_context(["S1", "S2", "S3"], allow_silent=False)
    assert sabda([rating(["S1", "S2", "S3"], ok=False)], ctx=no_silent).verdict == "SUPPORT"


def test_empty_packet_means_no_ratings_and_silence():
    empty = member_context([], allow_silent=True)
    assert sabda([], verdict="SILENT", ctx=empty).verdict == "SILENT"
    with pytest.raises(ValidationError):
        sabda([], verdict="REFUTE", ctx=empty)


def test_pratyaksa_verdict_needs_a_real_observation():
    base = {"basis": "b", "verdict": "SUPPORT", "confidence": 0.8}
    with pytest.raises(ValidationError, match="needs at least one observation"):
        PratyaksaOutput.model_validate({**base, "observations": []}, context=CTX)
    with pytest.raises(ValidationError, match="not in the packet"):
        PratyaksaOutput.model_validate({**base, "observations": [{"snippet_id": "S7", "observation": "x"}]},
                                       context=CTX)
    ok = PratyaksaOutput.model_validate({**base, "observations": [{"snippet_id": "S2", "observation": "x"}]},
                                        context=CTX)
    assert ok.evidence_ids == ["S2"]


def test_unknown_citations_rejected_for_every_member():
    for schema in (AgentOutput, AnumanaOutput, UpamanaOutput):
        with pytest.raises(ValidationError, match="not in the packet"):
            schema.model_validate({"basis": "b", "evidence_ids": ["S1", "D4-S2"], "verdict": "REFUTE",
                                   "confidence": 0.6}, context=CTX)


def test_silent_rejected_when_disallowed():
    with pytest.raises(ValidationError, match="SILENT is not available"):
        AgentOutput.model_validate({"basis": "b", "verdict": "SILENT", "confidence": 0},
                                   context=member_context(["S1"], allow_silent=False))


def test_error_message_is_short_and_does_not_echo_the_reply():
    long_basis = "x" * 5000
    try:
        SabdaOutput.model_validate({"source_ratings": [], "basis": long_basis, "verdict": "SUPPORT",
                                    "confidence": 0.8}, context=CTX)
    except ValidationError as e:
        msg = describe_error(e)
    assert "missing" in msg and long_basis not in msg and len(msg) < 400


def test_fake_replies_satisfy_every_rule():
    for schema in (PratyaksaOutput, AnumanaOutput, UpamanaOutput, SabdaOutput, AgentOutput):
        for ids in (["S1", "S2", "S3"], []):
            for allow_silent in (True, False):
                ctx = member_context(ids, allow_silent)
                for seed in range(5):
                    schema.model_validate(fake_reply(schema, random.Random(seed), ctx), context=ctx)


def test_every_panel_condition_runs_without_errors_on_fake(tmp_path, prompts, toy_items):
    llm = LLM(ModelConfig(provider="fake", name="fake"), Cache(tmp_path / "c.sqlite"))
    for name, cond in CONDITIONS.items():
        if cond.kind != "panel":
            continue
        for item in toy_items:
            pred = run_panel(item, cond, Recorder(llm), prompts)
            assert pred.errors == 0, (name, item.id, [p.error for p in pred.positions if p.error])


def test_items_reject_duplicate_snippet_ids():
    from pramana_panel.schemas import Item
    with pytest.raises(ValidationError, match="repeated \\['S1'\\]"):
        Item(id="x", dataset="t", claim="c", packet=[{"id": "S1", "text": "a"}, {"id": "S1", "text": "b"}])


def test_request_schema_requires_every_field_and_limits_ids():
    from pramana_panel.llm import request_schema
    js = request_schema(SabdaOutput, member_context(["S1", "S2"], True))
    assert set(js["required"]) == set(js["properties"])
    rating = js["$defs"]["SourceRating"]
    assert set(rating["required"]) == set(rating["properties"])
    assert rating["properties"]["snippet_ids"]["items"]["enum"] == ["S1", "S2"]
    assert js["properties"]["source_ratings"]["minItems"] == 1
    assert js["properties"]["evidence_ids"]["items"]["enum"] == ["S1", "S2"]
    assert js["properties"]["basis"]["minLength"] == 1
    obs = request_schema(PratyaksaOutput, member_context(["S1"], True))["$defs"]["Observation"]
    assert obs["properties"]["snippet_id"]["enum"] == ["S1"]


def test_request_schema_for_an_empty_packet_allows_no_citations():
    from pramana_panel.llm import request_schema
    js = request_schema(SabdaOutput, member_context([], True))
    assert js["properties"]["source_ratings"]["maxItems"] == 0
    assert js["properties"]["evidence_ids"]["maxItems"] == 0
    assert request_schema(PratyaksaOutput, member_context([], True))["properties"]["observations"]["maxItems"] == 0


def _scripted_llm(tmp_path, reply):
    llm = LLM(ModelConfig(provider="fake", name="fake"), Cache(tmp_path / "c.sqlite"))
    llm._raw = lambda *a, **k: ("k", reply, False, 1, 1)
    return llm


def test_groundless_verdict_is_overruled_not_an_error(tmp_path, prompts, toy_items):
    import json
    reply = json.dumps({"observations": [], "basis": "it is so", "evidence_ids": [], "background_premises": [],
                        "revision_reason": None, "verdict": "SUPPORT", "confidence": 0.9})
    cond = CONDITIONS["pramana-minus-sabda"]
    llm = _scripted_llm(tmp_path, reply)
    from pramana_panel.graph import member as member_node
    from types import SimpleNamespace
    from pramana_panel.graph import PanelContext
    ctx = SimpleNamespace(context=PanelContext(condition=cond, llm=Recorder(llm), prompts=prompts))
    task = {"item": toy_items[0], "round": 1, "member": cond.members[0], "positions": [], "judges": []}
    pos = member_node(task, ctx)["positions"][0]
    assert pos.role == "pratyaksa" and pos.verdict == "SILENT" and pos.overruled
    assert pos.error is None and "observation" in pos.violation and pos.output["verdict"] == "SUPPORT"


def test_incomplete_ratings_are_kept_with_the_violation_recorded(tmp_path, prompts, toy_items):
    import json
    reply = json.dumps({"source_ratings": [{"snippet_ids": ["S1"], "firsthand": True, "sincere": True,
                                            "competent": True, "note": "lab report"}],
                        "basis": "the lab measured it", "evidence_ids": ["S1"], "background_premises": [],
                        "revision_reason": None, "verdict": "SUPPORT", "confidence": 0.8})
    cond = CONDITIONS["pramana"]
    from types import SimpleNamespace
    from pramana_panel.graph import PanelContext, member as member_node
    ctx = SimpleNamespace(context=PanelContext(condition=cond, llm=Recorder(_scripted_llm(tmp_path, reply)),
                                               prompts=prompts))
    sabda_member = next(m for m in cond.members if m.role == "sabda")
    pos = member_node({"item": toy_items[0], "round": 1, "member": sabda_member, "positions": [], "judges": []},
                      ctx)["positions"][0]
    assert pos.verdict == "SUPPORT" and not pos.overruled and pos.error is None
    assert "missing ['S2']" in pos.violation
