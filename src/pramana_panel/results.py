"""Reading run outputs. Kept free of heavy imports (no LangGraph), so notebooks can use it safely."""

from __future__ import annotations

from pathlib import Path

from .schemas import Prediction


def read_predictions(path: Path) -> list[Prediction]:
    """One prediction per item; if an item was written twice, the later line wins."""
    file = path / "predictions.jsonl" if path.is_dir() else path
    if not file.exists():
        return []
    text = file.read_text()
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]  # drop a line cut off mid-write (crash or mid-copy sync)
    by_item: dict[str, Prediction] = {}
    for line in text.splitlines():
        if line.strip():
            p = Prediction.model_validate_json(line)
            by_item[p.item_id] = p
    return list(by_item.values())


def repair_jsonl(file: Path) -> None:
    """Truncate an incomplete last line so new lines are not appended onto it."""
    if not file.exists():
        return
    data = file.read_bytes()
    if data and not data.endswith(b"\n"):
        file.write_bytes(data[: data.rfind(b"\n") + 1])


def calls_per_item(panel_run: Path) -> dict[str, int]:
    """Per-item LLM call counts of a finished run, for compute-matched self-consistency."""
    return {p.item_id: p.n_calls for p in read_predictions(panel_run)}
