"""The panel as a LangGraph.

    START -> load_item -> [member x N, parallel via Send] -> judge
    judge -> finalize                      if stop_reason(...) is set
    judge -> advance -> [member x N] ...   otherwise
    finalize -> END

Round 1 is blind. From round 2 each member sees its peers' previous positions
and the judge's notes. The panel stops when the non-silent members agree, when
nobody changed verdict, or at max_rounds.
"""

from __future__ import annotations

import json
import operator
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from statistics import mean
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import Send

from .conditions import ROLES, Condition, Member
from pydantic import ValidationError

from .llm import Recorder, parse_reply
from .prompts import PromptBook
from .schemas import (
    VERDICT_TO_LABEL,
    AgentOutput,
    Item,
    JudgeOutput,
    JudgeRecord,
    Position,
    Prediction,
    member_context,
)

_COMMON_FIELDS = set(AgentOutput.model_fields)


class PanelState(TypedDict, total=False):
    item: Item
    round: int
    positions: Annotated[list[Position], operator.add]
    judges: Annotated[list[JudgeRecord], operator.add]
    final: dict


class MemberTask(TypedDict):
    item: Item
    round: int
    member: Member
    positions: list[Position]
    judges: list[JudgeRecord]


@dataclass
class PanelContext:
    condition: Condition
    llm: Recorder
    prompts: PromptBook
    max_rounds: int = 3


# --- pure helpers (unit-tested) ------------------------------------------------


def round_positions(positions: list[Position], rnd: int) -> list[Position]:
    return [p for p in positions if p.round == rnd]


def stop_reason(positions: list[Position], rnd: int, max_rounds: int) -> str | None:
    current = round_positions(positions, rnd)
    if len({p.verdict for p in current if p.verdict != "SILENT"}) <= 1:
        return "agreement"
    if rnd > 1:
        before = {p.member: p.verdict for p in round_positions(positions, rnd - 1)}
        if all(before.get(p.member) == p.verdict for p in current):
            return "no_change"
    if rnd >= max_rounds:
        return "max_rounds"
    return None


def majority_decision(positions: list[Position]) -> tuple[str, str | None, float]:
    """Majority of non-silent members; a tie or an all-silent panel is saṃśaya (confidence 0.5)."""
    votes = Counter(p.verdict for p in positions if p.verdict != "SILENT")
    ranked = votes.most_common()
    if not ranked or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        return "samsaya", None, 0.5
    winner = ranked[0][0]
    return "nirnaya", VERDICT_TO_LABEL[winner], mean(p.confidence for p in positions if p.verdict == winner)


def citation_flags(item: Item, positions: list[Position], display: dict[str, str]) -> list[str]:
    """Defects the code can detect without a model: these become asiddha for the judge."""
    known = {s.id for s in item.packet}
    flags = []
    for p in positions:
        name = display[p.member]
        if p.error:
            flags.append(f"{name}: output could not be parsed and was recorded as SILENT.")
        if p.overruled:
            flags.append(f"{name}: verdict {p.output.get('verdict')} overruled to SILENT, because it rests on no "
                         "grounds of its own pramāṇa.")
        elif p.violation:
            flags.append(f"{name}: reply kept despite a rule it still broke: {p.violation[:200]}")
        unknown = [e for e in p.evidence_ids if e not in known]
        if unknown:
            flags.append(f"{name} cites snippet IDs that are not in the packet: {', '.join(unknown)}.")
        if p.verdict == "SILENT":
            continue
        if p.role == "pratyaksa" and not p.output.get("observations"):
            flags.append(f"{name} gives a verdict without citing any observation.")
        if p.role == "sabda" and not any(r.get("apta") for r in p.output.get("source_ratings", [])):
            flags.append(f"{name} gives a verdict although it rated no source as āpta.")
    return flags


def _view(p: Position, display: dict[str, str]) -> dict:
    """How a position is shown to peers and to the judge."""
    details = {k: v for k, v in p.output.items() if k not in _COMMON_FIELDS}
    return {
        "display": display[p.member],
        "verdict": p.verdict,
        "confidence": p.confidence,
        "evidence_ids": p.evidence_ids,
        "basis": p.output.get("basis", ""),
        "background_premises": p.output.get("background_premises", []),
        "revision_reason": p.output.get("revision_reason"),
        "details": json.dumps(details, ensure_ascii=False) if any(details.values()) else "",
    }


# --- nodes ---------------------------------------------------------------------


def load_item(state: PanelState) -> dict:
    return {"round": 1}


def fan_out(state: PanelState, runtime: Runtime[PanelContext]) -> list[Send]:
    return [
        Send("member", MemberTask(item=state["item"], round=state["round"], member=m,
                                  positions=state.get("positions", []), judges=state.get("judges", [])))
        for m in runtime.context.condition.members
    ]


def member(task: MemberTask, runtime: Runtime[PanelContext]) -> dict:
    ctx = runtime.context
    cond, m, rnd, item = ctx.condition, task["member"], task["round"], task["item"]
    role = ROLES[m.role]
    display = {x.name: x.display for x in cond.members}

    own = peers = notes = None
    if rnd > 1:
        prev = round_positions(task["positions"], rnd - 1)
        own = next(_view(p, display) for p in prev if p.member == m.name)
        peers = [_view(p, display) for p in prev if p.member != m.name]
        last = task["judges"][-1]
        notes = [n["note"] for n in last.output.get("notes_to_members", []) if n.get("member") == m.display]
        notes += [f"{c['defect']} ({', '.join(c['members'])}): {c['explanation']}"
                  for c in last.output.get("conflicts", [])]

    system = ctx.prompts.render(role.prompt, allow_silent=cond.allow_silent, independence=cond.independence)
    user = ctx.prompts.render("member_turn.md.j2", item=item, round=rnd, max_rounds=ctx.max_rounds,
                              own=own, peers=peers, notes=notes or [], allow_silent=cond.allow_silent)
    source = cond.shares_round1 if rnd == 1 and cond.shares_round1 else cond.name
    result = ctx.llm.complete(system, user, role.schema, nonce=f"{source}/{m.name}/r{rnd}",
                              context=member_context([s.id for s in item.packet], cond.allow_silent))

    out, violation = result.parsed, None
    if out is None and result.text:
        # The reply still broke a packet or role rule after correction: read it without those rules,
        # keep it, and record the violation. Unreadable replies stay errors.
        try:
            out, violation = parse_reply(result.text, role.schema), result.error
        except (ValidationError, ValueError):
            out = None
    if out is None:
        pos = Position(member=m.name, role=m.role, round=rnd, verdict="SILENT", confidence=0.0, error=result.error)
    else:
        verdict, overruled, error = out.verdict, False, None
        if violation and verdict != "SILENT" and cond.allow_silent and lacks_grounds(m.role, out):
            verdict, overruled = "SILENT", True  # its own pramāṇa gives it nothing to stand on
        if verdict == "SILENT" and not cond.allow_silent:
            error = "answered SILENT although SILENT is disallowed in this condition"
        pos = Position(member=m.name, role=m.role, round=rnd, verdict=verdict,
                       confidence=0.0 if verdict == "SILENT" else out.confidence,
                       evidence_ids=out.evidence_ids, output=out.model_dump(), error=error,
                       violation=violation, overruled=overruled)
    return {"positions": [pos]}


def lacks_grounds(role: str, out) -> bool:
    """A verdict with no grounds of the member's own pramāṇa: no observation, or no āpta source."""
    if role == "pratyaksa":
        return not out.observations
    if role == "sabda":
        return not any(r.apta for r in out.source_ratings)
    return False


def judge(state: PanelState, runtime: Runtime[PanelContext]) -> dict:
    ctx = runtime.context
    cond, rnd, item = ctx.condition, state["round"], state["item"]
    display = {x.name: x.display for x in cond.members}
    current = round_positions(state["positions"], rnd)
    current.sort(key=lambda p: [m.name for m in cond.members].index(p.member))
    flags = citation_flags(item, current, display)

    if cond.judge == "majority":
        decision, verdict, conf = majority_decision(current)
        return {"judges": [JudgeRecord(round=rnd, mode="majority", flags=flags, decision=decision,
                                       verdict=verdict, confidence=conf)]}

    before = {p.member: p.verdict for p in round_positions(state["positions"], rnd - 1)}
    views = [{**_view(p, display), "previous": before.get(p.member)} for p in current]
    system = ctx.prompts.render("judge.md.j2")
    user = ctx.prompts.render("judge_turn.md.j2", item=item, round=rnd, max_rounds=ctx.max_rounds,
                              positions=views, flags=flags)
    result = ctx.llm.complete(system, user, JudgeOutput, nonce=f"{cond.name}/judge/r{rnd}")
    if result.parsed is None:
        decision, verdict, conf = majority_decision(current)
        record = JudgeRecord(round=rnd, mode="llm", flags=flags, decision=decision, verdict=verdict,
                             confidence=conf, error=f"judge unparsable, majority fallback: {result.error}")
    else:
        out: JudgeOutput = result.parsed
        record = JudgeRecord(round=rnd, mode="llm", flags=flags, decision=out.decision, verdict=out.verdict,
                             confidence=out.confidence, output=out.model_dump())
    return {"judges": [record]}


def route(state: PanelState, runtime: Runtime[PanelContext]) -> str:
    return "finalize" if stop_reason(state["positions"], state["round"], runtime.context.max_rounds) else "advance"


def advance(state: PanelState) -> dict:
    return {"round": state["round"] + 1}


def finalize(state: PanelState, runtime: Runtime[PanelContext]) -> dict:
    last = state["judges"][-1]
    return {"final": {
        "decision": last.decision,
        "label": last.verdict if last.decision == "nirnaya" else "insufficient",
        "confidence": last.confidence,
        "stop_reason": stop_reason(state["positions"], state["round"], runtime.context.max_rounds),
    }}


@lru_cache(maxsize=1)
def build_graph():
    g = StateGraph(PanelState, context_schema=PanelContext)
    g.add_node("load_item", load_item)
    g.add_node("member", member)
    g.add_node("judge", judge)
    g.add_node("advance", advance)
    g.add_node("finalize", finalize)
    g.add_edge(START, "load_item")
    g.add_conditional_edges("load_item", fan_out, ["member"])
    g.add_edge("member", "judge")
    g.add_conditional_edges("judge", route, ["advance", "finalize"])
    g.add_conditional_edges("advance", fan_out, ["member"])
    g.add_edge("finalize", END)
    return g.compile()


def run_panel(item: Item, condition: Condition, llm: Recorder, prompts: PromptBook, max_rounds: int = 3) -> Prediction:
    ctx = PanelContext(condition=condition, llm=llm, prompts=prompts, max_rounds=max_rounds)
    state = build_graph().invoke({"item": item, "positions": [], "judges": []}, context=ctx)
    final = state["final"]
    positions, judges = state["positions"], state["judges"]
    return Prediction(
        item_id=item.id, dataset=item.dataset, condition=condition.name, gold=item.gold,
        label=final["label"], confidence=final["confidence"], decision=final["decision"],
        rounds=state["round"], stop_reason=final["stop_reason"],
        n_calls=llm.n_calls, n_cached=llm.n_cached, n_retries=llm.n_retries,
        prompt_tokens=llm.prompt_tokens, completion_tokens=llm.completion_tokens,
        errors=sum(p.error is not None for p in positions) + sum(j.error is not None for j in judges),
        positions=positions, judges=judges,
    )
