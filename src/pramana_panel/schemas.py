"""Data contracts: items, structured LLM outputs, and run records.

Field order in the *Output models is deliberate. Structured decoding emits
fields in schema order, so each member writes its grounds before its verdict.
Role-specific mixins are listed last in the bases so their fields come first
(pydantic collects fields in reverse MRO order).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, ValidationInfo, computed_field, field_validator, model_validator

Label = Literal["supported", "contradicted", "mixed", "insufficient"]
LABELS: tuple[str, ...] = ("supported", "contradicted", "mixed", "insufficient")
Verdict = Literal["SUPPORT", "REFUTE", "MIXED", "SILENT"]
Decision = Literal["nirnaya", "samsaya"]
SourceType = Literal["peer_reviewed", "government", "classical_text", "popular", "other"]
PramanaType = Literal["pratyaksa", "anumana", "upamana", "sabda", "none"]
Defect = Literal["badhita", "satpratipaksa", "asiddha", "savyabhicara", "none"]

VERDICT_TO_LABEL: dict[str, str] = {
    "SUPPORT": "supported",
    "REFUTE": "contradicted",
    "MIXED": "mixed",
    "SILENT": "insufficient",
}


def _clamp01(v: float) -> float:
    return min(1.0, max(0.0, float(v)))


# --- items -----------------------------------------------------------------


class Snippet(BaseModel):
    id: str
    text: str
    source: str = ""
    source_type: SourceType = "other"


class Item(BaseModel):
    id: str
    dataset: str
    claim: str
    packet: list[Snippet] = Field(default_factory=list)
    gold: Label | None = None
    split: Literal["dev", "test"] = "test"
    meta: dict = Field(default_factory=dict)

    @model_validator(mode="after")
    def _unique_snippet_ids(self) -> Item:
        ids = [s.id for s in self.packet]
        repeated = sorted({i for i in ids if ids.count(i) > 1})
        if repeated:
            raise ValueError(f"item {self.id}: snippet IDs must be unique, repeated {repeated}")
        return self


# --- panel member outputs ----------------------------------------------------


class AgentOutput(BaseModel):
    """What every panel member returns. Expertise and generic members use it as is."""

    basis: str = Field(min_length=1, description="Two to four sentences connecting your grounds to your verdict.")
    evidence_ids: list[str] = Field(default_factory=list, description="Packet snippet IDs you relied on.")
    background_premises: list[str] = Field(
        default_factory=list, description="Every premise you used that is not stated in the packet."
    )
    revision_reason: str | None = Field(
        default=None, description="From round 2: why you changed your verdict. Null if unchanged."
    )
    verdict: Verdict
    confidence: float = Field(
        description="SUPPORT/REFUTE/MIXED: probability the verdict is correct, above 0 and at most 1. SILENT: 0."
    )

    @field_validator("confidence")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return _clamp01(v)

    @model_validator(mode="after")
    def _complete(self, info: ValidationInfo) -> AgentOutput:
        # Raising here makes LLM.complete send the message back and ask for a corrected reply.
        # The validation context (see member_context) carries the packet's snippet IDs and
        # whether SILENT is allowed; without a context these checks are skipped.
        ctx = info.context or {}
        if not self.basis.strip():
            raise ValueError("basis is empty: state your grounds, or why your grounds do not settle the claim")
        if self.verdict != "SILENT" and self.confidence <= 0:
            raise ValueError(f"confidence is 0 with verdict {self.verdict}: give the probability, "
                             "above 0, that this verdict is correct")
        if self.verdict == "SILENT" and ctx.get("allow_silent") is False:
            raise ValueError("SILENT is not available here: return SUPPORT, REFUTE or MIXED")
        ids = ctx.get("snippet_ids")
        if ids is not None:
            unknown = [e for e in self.evidence_ids if e not in ids]
            if unknown:
                raise ValueError(f"evidence_ids {unknown} are not in the packet; valid IDs are {ids or 'none'}")
        return self


def member_context(snippet_ids: list[str], allow_silent: bool) -> dict:
    """Validation context for member outputs: what the reply may cite, and whether it may be SILENT."""
    return {"snippet_ids": list(snippet_ids), "allow_silent": allow_silent}


class Observation(BaseModel):
    snippet_id: str
    observation: str


class _PratyaksaFields(BaseModel):
    observations: list[Observation] = Field(default_factory=list)


class Avayava(BaseModel):
    """The five-membered argument (pañcāvayava), Nyāya Sūtra 1.1.32."""

    pratijna: str = Field(description="Thesis: the claim or its denial, stated for this case.")
    hetu: str = Field(description="Reason: a property this case is established to have.")
    udaharana: str = Field(description="Example: the general rule (vyāpti) with an instance where it holds.")
    upanaya: str = Field(description="Application: this case has the reason the rule covers.")
    nigamana: str = Field(description="Conclusion.")


class _AnumanaFields(BaseModel):
    avayava: Avayava | None = None
    vipaksa_check: str = Field(default="", description="The counter-instance you looked for, and what you found.")


class _UpamanaFields(BaseModel):
    analogue: str | None = None
    analogue_status: str = ""
    shared_features: list[str] = Field(default_factory=list)
    differing_features: list[str] = Field(default_factory=list)


class SourceRating(BaseModel):
    """One rating per distinct source: āpta is a property of the speaker, not of each sentence."""

    snippet_ids: list[str] = Field(description="Every snippet from this source.")
    firsthand: bool
    sincere: bool
    competent: bool
    note: str = Field(default="", description="One sentence.")

    @computed_field
    @property
    def apta(self) -> bool:
        return self.firsthand and self.sincere and self.competent


class _SabdaFields(BaseModel):
    source_ratings: list[SourceRating] = Field(default_factory=list)


class PratyaksaOutput(AgentOutput, _PratyaksaFields):
    @model_validator(mode="after")
    def _cite_observations(self, info: ValidationInfo) -> PratyaksaOutput:
        """Observations must cite real snippets; each one counts as a citation; a verdict needs one."""
        ctx = info.context or {}
        ids = ctx.get("snippet_ids")
        if ids is not None:
            unknown = [o.snippet_id for o in self.observations if o.snippet_id not in ids]
            if unknown:
                raise ValueError(f"observations cite {unknown}, which are not in the packet; valid IDs are {ids or 'none'}")
        for o in self.observations:
            if o.snippet_id not in self.evidence_ids:
                self.evidence_ids.append(o.snippet_id)
        if ctx and self.verdict != "SILENT" and not self.observations and ctx.get("allow_silent") is not False:
            raise ValueError("a perception verdict needs at least one observation with its snippet ID; "
                             "list them in observations, or return SILENT")
        return self


class AnumanaOutput(AgentOutput, _AnumanaFields):
    pass


class UpamanaOutput(AgentOutput, _UpamanaFields):
    pass


class SabdaOutput(AgentOutput, _SabdaFields):
    @model_validator(mode="after")
    def _rate_every_source(self, info: ValidationInfo) -> SabdaOutput:
        """Every snippet is covered by exactly one source rating; a verdict needs an āpta source."""
        ctx = info.context or {}
        ids = ctx.get("snippet_ids")
        if ids is not None:
            covered = [i for r in self.source_ratings for i in r.snippet_ids]
            missing = [i for i in ids if i not in covered]
            unknown = sorted({i for i in covered if i not in ids})
            repeated = sorted({i for i in covered if covered.count(i) > 1})
            if missing or unknown or repeated:
                raise ValueError("source_ratings must cover every snippet exactly once, one rating per distinct "
                                 f"source: missing {missing}, not in packet {unknown}, rated twice {repeated}")
        if ctx and self.verdict != "SILENT" and not any(r.apta for r in self.source_ratings) \
                and ctx.get("allow_silent") is not False:
            raise ValueError("your verdict rests on testimony, but no source is rated āpta. Check each rating "
                             "against its note; if no source meets all three criteria, return SILENT")
        return self


# --- judge -------------------------------------------------------------------


class Conflict(BaseModel):
    members: list[str]
    defect: Defect
    explanation: str


class MemberNote(BaseModel):
    member: str
    note: str


class JudgeOutput(BaseModel):
    conflicts: list[Conflict] = Field(default_factory=list)
    notes_to_members: list[MemberNote] = Field(default_factory=list)
    rationale: str
    decision: Decision
    verdict: Literal["supported", "contradicted", "mixed"] | None = None
    confidence: float

    @field_validator("confidence")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return _clamp01(v)

    @model_validator(mode="after")
    def _verdict_matches_decision(self) -> JudgeOutput:
        if self.decision == "nirnaya" and self.verdict is None:
            raise ValueError("decision 'nirnaya' requires a verdict")
        if self.confidence <= 0:
            what = "the verdict is correct" if self.decision == "nirnaya" else "the claim cannot be settled"
            raise ValueError(f"confidence is 0: give the probability, above 0, that {what}")
        if self.decision == "samsaya":
            self.verdict = None
        return self


# --- baselines and fidelity ----------------------------------------------------


class LabelOutput(BaseModel):
    """Single-answer output used by chain-of-thought, self-consistency and debate."""

    reasoning: str
    label: Label
    confidence: float

    @field_validator("confidence")
    @classmethod
    def _clamp(cls, v: float) -> float:
        return _clamp01(v)


class FidelityOutput(BaseModel):
    rationale: str
    primary: PramanaType
    secondary: list[PramanaType] = Field(default_factory=list)


# --- run records ---------------------------------------------------------------


class Position(BaseModel):
    member: str
    role: str
    round: int
    verdict: Verdict
    confidence: float
    evidence_ids: list[str] = Field(default_factory=list)
    output: dict = Field(default_factory=dict)
    error: str | None = None  # no usable reply: recorded as SILENT
    violation: str | None = None  # a rule the final reply still broke after correction
    overruled: bool = False  # verdict set to SILENT because the reply had no grounds of its pramāṇa


class JudgeRecord(BaseModel):
    round: int
    mode: Literal["llm", "majority"]
    flags: list[str] = Field(default_factory=list)
    decision: Decision
    verdict: Literal["supported", "contradicted", "mixed"] | None = None
    confidence: float
    output: dict = Field(default_factory=dict)
    error: str | None = None


class Prediction(BaseModel):
    item_id: str
    dataset: str
    condition: str
    gold: Label | None
    label: Label
    confidence: float
    decision: Decision | None = None
    rounds: int = 1
    stop_reason: str = ""
    n_calls: int = 0
    n_cached: int = 0
    n_retries: int = 0  # replies sent back for correction (schema or rule violations)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    errors: int = 0
    fingerprint: str = ""  # the prompts, item and settings it was made with (runner.fingerprint)
    positions: list[Position] = Field(default_factory=list)
    judges: list[JudgeRecord] = Field(default_factory=list)
    samples: list[dict] = Field(default_factory=list)

    @property
    def abstained(self) -> bool:
        return self.label == "insufficient"

    @property
    def correct(self) -> bool:
        return self.gold is not None and self.label == self.gold
