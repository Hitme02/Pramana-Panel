"""Write the moderator-prompt variants in prompts/pe1/ from the frozen prompts/v1 originals.

Each variant changes ONE component of the frozen moderator prompt, by exact text edits that must
each match once, so `diff prompts/v1/judge.md.j2 prompts/pe1/judge_<variant>.md.j2` shows the
whole manipulation. prompts/v1 is never modified.

    PYTHONPATH=src .venv/bin/python scripts/pe_paper/make_judge_prompts.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V1, PE = ROOT / "prompts/v1", ROOT / "prompts/pe1"
SYSTEM = (V1 / "judge.md.j2").read_text()
TURN = (V1 / "judge_turn.md.j2").read_text()


def edit(text: str, pairs: list[tuple[str, str]]) -> str:
    for old, new in pairs:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"expected exactly one match, found {n}: {old[:70]!r}")
        text = text.replace(old, new)
    return text


RULE1 = "1. Judge grounds, not confidence numbers or the count of votes.\n"
DEFECTS_START = "# Defects\n"
DEFECTS_END = "# Notes to members\n"
TASK_FULL = ("Reply with one JSON object only. Name the conflicts and their defects, write notes for members who "
             "should re-examine something, explain your rationale, then give your decision, verdict and confidence. "
             "Refer to members by the names used above.")

# --- system prompts -------------------------------------------------------------------------------
novote = edit(SYSTEM, [
    (RULE1, ""),
    ("2. A SILENT member", "1. A SILENT member"),
    ("3. Agreement reached", "2. Agreement reached"),
    ("4. Treat the automatic", "3. Treat the automatic"),
])

i, j = SYSTEM.index(DEFECTS_START), SYSTEM.index(DEFECTS_END)
notax = SYSTEM[:i] + SYSTEM[j:]

plain = edit(SYSTEM, [
    ("You are the moderator (madhyastha) of a panel", "You are the moderator of a panel"),
    ("whether the panel's positions support an ascertained answer.", "whether the panel's positions support a settled answer."),
    ("- badhita (bādhita, sublated): ", "- overridden: "),
    ("- satpratipaksa (satpratipakṣa, counterbalanced): ", "- counterbalanced: "),
    ("- asiddha (unestablished): ", "- unsupported: "),
    ("is not asiddha merely because", "is not unsupported merely because"),
    ("- savyabhicara (savyabhicāra, inconclusive): ", "- inconclusive: "),
    ("- nirnaya (nirṇaya, ascertainment; Nyāya Sūtra 1.1.41: ascertaining the matter after deliberating on thesis "
     "and counter-thesis). Choose this", "- decide: Choose this"),
    ("- samsaya (saṃśaya, doubt; Nyāya Sūtra 1.1.23). Choose this", "- abstain: Choose this"),
    ("For nirnaya, the probability", "For decide, the probability"),
    ("For samsaya, the probability", "For abstain, the probability"),
])

MINIMAL = (
    "You are the moderator of a panel whose members evaluate a claim against an evidence packet. Read the members' "
    "positions and give the panel's answer: supported, contradicted, mixed (part of the claim is well grounded and "
    "part is defeated), or insufficient (the positions cannot settle the claim). Give a short rationale first, then "
    "the answer and your confidence: the probability, above 0 and at most 1, that the answer is correct.\n"
)

# --- user turns: the same data; only the task line or an added vote count differs -----------------
turn = edit(TURN, [
    ("# Automatic checks\n", "{% if tally %}\n# Vote count\n{{ tally }}\n\n{% endif %}\n# Automatic checks\n"),
    (TASK_FULL, "{{ task }}"),
])
TASKS = {
    "full": TASK_FULL,
    "notax": ("Reply with one JSON object only. Name the conflicts, write notes for members who should re-examine "
              "something, explain your rationale, then give your decision, verdict and confidence. Refer to members "
              "by the names used above."),
    "min": "Reply with one JSON object only: your rationale, then the answer and your confidence.",
}

PE.mkdir(exist_ok=True)
files = {
    "judge_full.md.j2": SYSTEM,
    "judge_novote.md.j2": novote,
    "judge_notax.md.j2": notax,
    "judge_plain.md.j2": plain,
    "judge_min.md.j2": MINIMAL,
    "judge_turn.md.j2": turn,
    "_packet.md.j2": (V1 / "_packet.md.j2").read_text(),
}
for name, text in files.items():
    (PE / name).write_text(text)
(PE / "tasks.txt").write_text("".join(f"{k}: {v}\n" for k, v in TASKS.items()))
print("wrote", ", ".join(files), "to", PE)
