"""Single-model baselines: chain-of-thought, self-consistency, and Du et al. (2024) debate.

All three answer in the same four-label space as the panel. Self-consistency is
the compute-matched control: give it the panel's per-item call count (`n`).
"""

from __future__ import annotations

from collections import Counter

from .conditions import Condition
from .llm import Recorder
from .prompts import PromptBook
from .schemas import Item, LabelOutput, Prediction


def vote(samples: list[dict]) -> tuple[str, float]:
    """Majority label and its vote share. Ties go to the higher mean confidence, then label order."""
    valid = [s for s in samples if s.get("label")]
    if not valid:
        return "insufficient", 0.0
    counts = Counter(s["label"] for s in valid)

    def strength(label: str) -> tuple[int, float, str]:
        confs = [s["confidence"] for s in valid if s["label"] == label]
        return counts[label], sum(confs) / len(confs), label

    winner = max(counts, key=strength)
    return winner, counts[winner] / len(valid)


def _sample(llm: Recorder, prompts: PromptBook, item: Item, nonce: str, user_template: str = "baselines/cot_user.md.j2",
            **extra) -> dict:
    system = prompts.render("baselines/cot_system.md.j2")
    user = prompts.render(user_template, item=item, **extra)
    r = llm.complete(system, user, LabelOutput, nonce=nonce)
    if r.parsed is None:
        return {"label": None, "confidence": 0.0, "reasoning": "", "error": r.error}
    return {**r.parsed.model_dump(), "error": None}


def _prediction(item: Item, condition: Condition, llm: Recorder, samples: list[dict], label: str, conf: float,
                rounds: int = 1) -> Prediction:
    return Prediction(
        item_id=item.id, dataset=item.dataset, condition=condition.name, gold=item.gold,
        label=label, confidence=conf, rounds=rounds,
        n_calls=llm.n_calls, n_cached=llm.n_cached, n_retries=llm.n_retries,
        prompt_tokens=llm.prompt_tokens, completion_tokens=llm.completion_tokens,
        errors=sum(s["error"] is not None for s in samples), samples=samples,
    )


def run_cot(item: Item, condition: Condition, llm: Recorder, prompts: PromptBook) -> Prediction:
    s = _sample(llm, prompts, item, nonce="cot")
    label = s["label"] or "insufficient"
    return _prediction(item, condition, llm, [s], label, s["confidence"])


def run_self_consistency(item: Item, condition: Condition, llm: Recorder, prompts: PromptBook, n: int) -> Prediction:
    samples = [_sample(llm, prompts, item, nonce=f"sc/{i}") for i in range(n)]
    label, share = vote(samples)
    return _prediction(item, condition, llm, samples, label, share)


def run_debate(item: Item, condition: Condition, llm: Recorder, prompts: PromptBook,
               n_agents: int = 3, n_rounds: int = 2) -> Prediction:
    answers = [_sample(llm, prompts, item, nonce=f"debate/a{a}/r1") for a in range(n_agents)]
    history = [answers]
    for rnd in range(2, n_rounds + 1):
        prev = history[-1]
        answers = [
            _sample(llm, prompts, item, nonce=f"debate/a{a}/r{rnd}", user_template="baselines/debate_user.md.j2",
                    own=prev[a], others=[o for j, o in enumerate(prev) if j != a and o["label"]])
            for a in range(n_agents)
        ]
        history.append(answers)
    label, share = vote(history[-1])
    samples = [{**s, "agent": a, "round": r} for r, ans in enumerate(history, 1) for a, s in enumerate(ans)]
    return _prediction(item, condition, llm, samples, label, share, rounds=n_rounds)
