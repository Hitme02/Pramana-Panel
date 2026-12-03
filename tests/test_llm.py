import pytest

from pramana_panel.llm import parse_reply
from pramana_panel.schemas import AnumanaOutput, JudgeOutput, LabelOutput, SabdaOutput


def test_cache_hit_and_nonce_separation(fake_llm):
    a = fake_llm.complete("sys", "user", LabelOutput, nonce="x")
    b = fake_llm.complete("sys", "user", LabelOutput, nonce="x")
    c = fake_llm.complete("sys", "user", LabelOutput, nonce="y")
    assert not a.cached and b.cached and not c.cached
    assert a.text == b.text and a.key != c.key


def test_parse_reply_tolerates_think_blocks_and_fences():
    text = '<think>hmm {"no": 1}</think>\n```json\n{"reasoning": "r", "label": "mixed", "confidence": 2}\n```'
    out = parse_reply(text, LabelOutput)
    assert out.label == "mixed" and out.confidence == 1.0


def test_parse_reply_rejects_bad_label():
    with pytest.raises(Exception):
        parse_reply('{"reasoning": "r", "label": "true", "confidence": 0.5}', LabelOutput)


def test_judge_nirnaya_requires_verdict():
    with pytest.raises(Exception):
        JudgeOutput.model_validate({"rationale": "r", "decision": "nirnaya", "confidence": 0.5})
    out = JudgeOutput.model_validate({"rationale": "r", "decision": "samsaya", "verdict": "supported", "confidence": 0.5})
    assert out.verdict is None


def test_reasoning_fields_precede_verdict():
    for schema in (AnumanaOutput, SabdaOutput):
        fields = list(schema.model_fields)
        assert fields.index("basis") < fields.index("verdict") < fields.index("confidence")
        assert fields[0] in ("avayava", "source_ratings")


def test_apta_is_computed_not_asked():
    assert "apta" not in str(SabdaOutput.model_json_schema())
    r = SabdaOutput.model_validate({"source_ratings": [{"snippet_ids": ["S1"], "firsthand": True, "sincere": True,
                                                        "competent": True}], "basis": "b", "verdict": "SUPPORT",
                                    "confidence": 0.7})
    assert r.model_dump()["source_ratings"][0]["apta"] is True


def test_full_context_window_is_an_error(tmp_path):
    from pramana_panel.llm import LLM, Cache, ModelConfig
    llm = LLM(ModelConfig(provider="fake", name="fake", context_window=50), Cache(tmp_path / "c.sqlite"))
    r = llm.complete("system " * 100, "user", LabelOutput, nonce="x")
    assert r.parsed is None and "context window full" in r.error


def test_member_output_rejects_empty_basis_and_zero_confidence():
    from pramana_panel.schemas import AgentOutput
    with pytest.raises(Exception, match="basis is empty"):
        AgentOutput.model_validate({"basis": " ", "verdict": "SILENT", "confidence": 0})
    with pytest.raises(Exception, match="confidence is 0"):
        AgentOutput.model_validate({"basis": "b", "verdict": "SUPPORT", "confidence": 0.0})
    assert AgentOutput.model_validate({"basis": "no data", "verdict": "SILENT", "confidence": 0}).verdict == "SILENT"


def test_pratyaksa_observations_count_as_citations():
    from pramana_panel.schemas import PratyaksaOutput
    out = PratyaksaOutput.model_validate({
        "observations": [{"snippet_id": "S1", "observation": "62 mg/L"}, {"snippet_id": "S2", "observation": "45"}],
        "basis": "b", "evidence_ids": ["S2"], "verdict": "SUPPORT", "confidence": 0.9})
    assert out.evidence_ids == ["S2", "S1"]


def test_zero_confidence_reply_is_retried(tmp_path):
    from pramana_panel.llm import LLM, Cache, ModelConfig
    from pramana_panel.schemas import AgentOutput
    llm = LLM(ModelConfig(provider="fake", name="fake"), Cache(tmp_path / "c.sqlite"))
    replies = iter(['{"basis": "b", "verdict": "SUPPORT", "confidence": 0}',
                    '{"basis": "b", "verdict": "SUPPORT", "confidence": 0.8}'])
    llm._raw = lambda messages, *a: ("k", next(replies), False, 1, 1)
    r = llm.complete("s", "u", AgentOutput, nonce="n")
    assert r.attempts == 2 and r.parsed.confidence == 0.8


def test_judge_confidence_must_be_positive():
    with pytest.raises(Exception, match="cannot be settled"):
        JudgeOutput.model_validate({"rationale": "r", "decision": "samsaya", "confidence": 0.0})
    assert JudgeOutput.model_validate({"rationale": "r", "decision": "samsaya", "confidence": 0.9}).confidence == 0.9
