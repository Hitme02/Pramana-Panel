"""The experimental conditions: which members sit on the panel, and how it decides.

Panel conditions share one graph and one judge prompt, so the member prompts
are the only manipulated variable. Every panel condition may answer SILENT
unless an ablation removes it, so abstention is compared on equal terms.

Ablations of the pramāṇa panel reuse its round-1 member replies (`shares_round1`):
the same prompt under the same nonce is the same cached reply. An ablation then
differs from the full panel only in what it removes, and costs far fewer calls.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from pydantic import BaseModel

from .schemas import AgentOutput, AnumanaOutput, PratyaksaOutput, SabdaOutput, UpamanaOutput


@dataclass(frozen=True)
class Role:
    name: str
    display: str  # how peers and the judge see this member
    prompt: str  # template path under prompts/<version>/
    schema: type[BaseModel]


ROLES: dict[str, Role] = {
    r.name: r
    for r in [
        Role("pratyaksa", "Pratyakṣa (perception)", "pramana/pratyaksa.md.j2", PratyaksaOutput),
        Role("anumana", "Anumāna (inference)", "pramana/anumana.md.j2", AnumanaOutput),
        Role("upamana", "Upamāna (comparison)", "pramana/upamana.md.j2", UpamanaOutput),
        Role("sabda", "Śabda (testimony)", "pramana/sabda.md.j2", SabdaOutput),
        Role("physician", "Physician", "expertise/physician.md.j2", AgentOutput),
        Role("agronomist", "Agricultural scientist", "expertise/agronomist.md.j2", AgentOutput),
        Role("hydrologist", "Hydrologist", "expertise/hydrologist.md.j2", AgentOutput),
        Role("methodologist", "Research methodologist", "expertise/methodologist.md.j2", AgentOutput),
        Role("generic", "Member", "generic/member.md.j2", AgentOutput),
    ]
}

PRAMANAS = ("pratyaksa", "anumana", "upamana", "sabda")
EXPERTS = ("physician", "agronomist", "hydrologist", "methodologist")


@dataclass(frozen=True)
class Member:
    name: str  # unique within the panel; enters the cache nonce
    role: str  # key into ROLES

    @property
    def display(self) -> str:
        base = ROLES[self.role].display
        return f"{base} {self.name.rsplit('_', 1)[-1]}" if self.role == "generic" else base


@dataclass(frozen=True)
class Condition:
    name: str
    kind: Literal["panel", "cot", "self_consistency", "debate"]
    members: tuple[Member, ...] = ()
    judge: Literal["llm", "majority"] = "llm"
    allow_silent: bool = True
    independence: bool = False  # expertise/generic only: add a non-conformity rule
    shares_round1: str = ""  # take round-1 member replies from this condition (identical prompts)
    description: str = ""


def _members(*roles: str) -> tuple[Member, ...]:
    return tuple(Member(r, r) for r in roles)


_PRAMANA = Condition(
    "pramana", "panel", _members(*PRAMANAS), description="Four pramāṇa members and the judge."
)

CONDITIONS: dict[str, Condition] = {
    c.name: c
    for c in [
        _PRAMANA,
        Condition("expertise", "panel", _members(*EXPERTS), description="Four domain experts and the same judge."),
        Condition(
            "expertise-indep", "panel", _members(*EXPERTS), independence=True,
            description="Experts told not to conform: controls for the pramāṇa non-conformity rule.",
        ),
        Condition(
            "generic", "panel", tuple(Member(f"generic_{i}", "generic") for i in range(1, 5)),
            description="Four identical members with no role.",
        ),
        replace(_PRAMANA, name="pramana-majority", judge="majority", shares_round1="pramana",
                description="Ablation: majority vote of non-silent members replaces the judge."),
        replace(_PRAMANA, name="pramana-nosilent", allow_silent=False,
                description="Ablation: members may not answer SILENT."),
        *[
            replace(_PRAMANA, name=f"pramana-minus-{p}", members=_members(*(q for q in PRAMANAS if q != p)),
                    shares_round1="pramana", description=f"Ablation: panel without {ROLES[p].display}.")
            for p in PRAMANAS
        ],
        Condition("cot", "cot", description="One chain-of-thought answer."),
        Condition("sc", "self_consistency",
                  description="Self-consistency: majority vote over N chain-of-thought samples (compute-matched)."),
        Condition("debate", "debate", description="Du et al. (2024) multi-agent debate, majority vote at the end."),
    ]
}


def get_condition(name: str) -> Condition:
    try:
        return CONDITIONS[name]
    except KeyError:
        raise SystemExit(f"unknown condition {name!r}; choose from: {', '.join(CONDITIONS)}") from None
