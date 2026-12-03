"""Moderator-prompt variants for the prompt-component study (prompts/pe1).

Each variant changes one component of the frozen v1 moderator prompt. Variants whose prompt no
longer defines the Nyāya labels get an output schema with the matching labels, so the prompt and
the constrained decoder never disagree. `to_label` maps every schema to the four gold labels.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from .schemas import JudgeOutput, MemberNote, _clamp01


class ConflictNoTax(BaseModel):
    members: list[str]
    explanation: str


class JudgeOutputNoTax(BaseModel):
    conflicts: list[ConflictNoTax] = Field(default_factory=list)
    notes_to_members: list[MemberNote] = Field(default_factory=list)
    rationale: str
    decision: Literal["nirnaya", "samsaya"]
    verdict: Literal["supported", "contradicted", "mixed"] | None = None
    confidence: float

    _clamp = field_validator("confidence")(classmethod(lambda cls, v: _clamp01(v)))

    @model_validator(mode="after")
    def _check(self):
        if self.decision == "nirnaya" and self.verdict is None:
            raise ValueError("decision 'nirnaya' requires a verdict")
        if self.confidence <= 0:
            raise ValueError("confidence is 0: give a probability above 0")
        if self.decision == "samsaya":
            self.verdict = None
        return self


class ConflictPlain(BaseModel):
    members: list[str]
    defect: Literal["overridden", "counterbalanced", "unsupported", "inconclusive", "none"]
    explanation: str


class JudgeOutputPlain(BaseModel):
    conflicts: list[ConflictPlain] = Field(default_factory=list)
    notes_to_members: list[MemberNote] = Field(default_factory=list)
    rationale: str
    decision: Literal["decide", "abstain"]
    verdict: Literal["supported", "contradicted", "mixed"] | None = None
    confidence: float

    _clamp = field_validator("confidence")(classmethod(lambda cls, v: _clamp01(v)))

    @model_validator(mode="after")
    def _check(self):
        if self.decision == "decide" and self.verdict is None:
            raise ValueError("decision 'decide' requires a verdict")
        if self.confidence <= 0:
            raise ValueError("confidence is 0: give a probability above 0")
        if self.decision == "abstain":
            self.verdict = None
        return self


class JudgeOutputMin(BaseModel):
    rationale: str
    answer: Literal["supported", "contradicted", "mixed", "insufficient"]
    confidence: float

    _clamp = field_validator("confidence")(classmethod(lambda cls, v: _clamp01(v)))


# variant -> (system template, turn task key, add vote count?, schema)
VARIANTS: dict[str, tuple[str, str, bool, type[BaseModel]]] = {
    "full": ("judge_full.md.j2", "full", False, JudgeOutput),        # the frozen prompt, sampled afresh
    "novote": ("judge_novote.md.j2", "full", False, JudgeOutput),    # minus "judge grounds, not ... votes"
    "tally": ("judge_full.md.j2", "full", True, JudgeOutput),        # plus the vote count in the turn
    "notax": ("judge_notax.md.j2", "notax", False, JudgeOutputNoTax),  # minus the defect taxonomy
    "plain": ("judge_plain.md.j2", "full", False, JudgeOutputPlain),  # Nyāya terms -> plain English
    "min": ("judge_min.md.j2", "min", False, JudgeOutputMin),        # a three-sentence moderator
}
SCHEMAS = {s.__name__: s for *_, s in VARIANTS.values()}


def to_label(parsed: BaseModel) -> tuple[str, str]:
    """(label, decision) for any variant's parsed reply; abstention is the label 'insufficient'."""
    if isinstance(parsed, JudgeOutputMin):
        return parsed.answer, ("abstain" if parsed.answer == "insufficient" else "decide")
    d = parsed.decision
    abstain = d in ("samsaya", "abstain")
    return ("insufficient" if abstain else parsed.verdict), ("abstain" if abstain else "decide")


def defects(parsed: BaseModel) -> list[str]:
    return [getattr(c, "defect", "") for c in getattr(parsed, "conflicts", [])]
