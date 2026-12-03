"""Evaluation metrics over a list of Predictions.

Correctness:  accuracy, macro-F1 (over the gold labels present).
Calibration:  ECE (equal-width bins), Brier score on correctness.
Abstention:   precision/recall of predicting "insufficient" (saṃśaya), risk-coverage, AURC.
Mechanism:    round-1 pairwise error correlation (phi), premature-consensus rate,
              member flip rates between the first and last round.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np

from .schemas import LABELS, VERDICT_TO_LABEL, Prediction


def _scored(preds: list[Prediction]) -> list[Prediction]:
    return [p for p in preds if p.gold is not None]


def accuracy(preds: list[Prediction]) -> float:
    ps = _scored(preds)
    return float(np.mean([p.correct for p in ps])) if ps else float("nan")


def macro_f1(preds: list[Prediction]) -> float:
    ps = _scored(preds)
    labels = [lab for lab in LABELS if any(p.gold == lab for p in ps)]
    f1s = []
    for lab in labels:
        tp = sum(p.label == lab and p.gold == lab for p in ps)
        fp = sum(p.label == lab and p.gold != lab for p in ps)
        fn = sum(p.label != lab and p.gold == lab for p in ps)
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s)) if f1s else float("nan")


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    if len(conf) == 0:
        return float("nan")
    bins = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            total += mask.mean() * abs(conf[mask].mean() - correct[mask].mean())
    return float(total)


def brier(conf: np.ndarray, correct: np.ndarray) -> float:
    return float(np.mean((conf - correct) ** 2)) if len(conf) else float("nan")


def abstention(preds: list[Prediction]) -> dict:
    ps = _scored(preds)
    abst = np.array([p.abstained for p in ps])
    insuff = np.array([p.gold == "insufficient" for p in ps])
    tp = int((abst & insuff).sum())
    return {
        "abstain_rate": float(abst.mean()) if len(ps) else float("nan"),
        "abstain_precision": tp / int(abst.sum()) if abst.sum() else float("nan"),
        "abstain_recall": tp / int(insuff.sum()) if insuff.sum() else float("nan"),
        "n_gold_insufficient": int(insuff.sum()),
    }


def risk_coverage(preds: list[Prediction]) -> tuple[np.ndarray, np.ndarray, float]:
    """Answer the most confident non-abstained items first. Abstentions are never covered.

    Returns coverage (fraction of all items answered), selective risk (error among answered), and
    AURC (mean selective risk over the curve; lower is better).
    """
    ps = _scored(preds)
    answered = sorted((p for p in ps if not p.abstained), key=lambda p: -p.confidence)
    if not answered:
        return np.array([]), np.array([]), float("nan")
    wrong = np.cumsum([not p.correct for p in answered])
    k = np.arange(1, len(answered) + 1)
    risk = wrong / k
    return k / len(ps), risk, float(risk.mean())


def _member_rounds(p: Prediction) -> dict[str, dict[int, str]]:
    out: dict[str, dict[int, str]] = defaultdict(dict)
    for pos in p.positions:
        out[pos.member][pos.round] = pos.verdict
    return out


def error_correlation(preds: list[Prediction], exclude_silent: bool = False) -> dict:
    """Phi coefficient between members' round-1 error indicators, for every pair.

    A member is in error when its verdict, mapped to a label (SILENT -> insufficient),
    differs from gold. With exclude_silent, a pair is scored only on items where both answered.
    """
    ps = [p for p in _scored(preds) if p.positions]
    if not ps:
        return {}
    members = sorted({pos.member for p in ps for pos in p.positions})
    errors: dict[str, dict[str, bool | None]] = {m: {} for m in members}
    for p in ps:
        for pos in p.positions:
            if pos.round == 1:
                silent = pos.verdict == "SILENT"
                errors[pos.member][p.item_id] = None if (exclude_silent and silent) else (
                    VERDICT_TO_LABEL[pos.verdict] != p.gold)
    pairs = {}
    for a, b in combinations(members, 2):
        common = [i for i in errors[a] if i in errors[b] and errors[a][i] is not None and errors[b][i] is not None]
        x = np.array([errors[a][i] for i in common], dtype=float)
        y = np.array([errors[b][i] for i in common], dtype=float)
        phi = float(np.corrcoef(x, y)[0, 1]) if len(common) > 1 and x.std() > 0 and y.std() > 0 else float("nan")
        pairs[f"{a}~{b}"] = {"phi": phi, "both_wrong": float((x * y).mean()) if len(common) else float("nan"),
                             "n": len(common)}
    phis = [v["phi"] for v in pairs.values() if not np.isnan(v["phi"])]
    return {"mean_phi": float(np.mean(phis)) if phis else float("nan"), "pairs": pairs}


def premature_consensus(preds: list[Prediction]) -> dict:
    """Items where every non-silent member agreed in round 1 and that shared verdict was wrong."""
    ps = [p for p in _scored(preds) if p.positions]
    consensus = wrong = 0
    for p in ps:
        r1 = {pos.verdict for pos in p.positions if pos.round == 1 and pos.verdict != "SILENT"}
        if len(r1) == 1:
            consensus += 1
            wrong += VERDICT_TO_LABEL[r1.pop()] != p.gold
    return {
        "round1_consensus_rate": consensus / len(ps) if ps else float("nan"),
        "premature_consensus_rate": wrong / len(ps) if ps else float("nan"),
    }


def flip_rates(preds: list[Prediction]) -> dict:
    """Member verdict changes from round 1 to the member's last round, over multi-round items."""
    right_to_wrong = wrong_to_right = changed = total = 0
    for p in _scored(preds):
        for rounds in _member_rounds(p).values():
            if len(rounds) < 2:
                continue
            first, last = rounds[min(rounds)], rounds[max(rounds)]
            total += 1
            changed += first != last
            ok_first, ok_last = VERDICT_TO_LABEL[first] == p.gold, VERDICT_TO_LABEL[last] == p.gold
            right_to_wrong += ok_first and not ok_last
            wrong_to_right += ok_last and not ok_first
    return {
        "member_trajectories": total,
        "flip_rate": changed / total if total else float("nan"),
        "right_to_wrong": right_to_wrong / total if total else float("nan"),
        "wrong_to_right": wrong_to_right / total if total else float("nan"),
    }


def summarize(preds: list[Prediction]) -> dict:
    ps = _scored(preds)
    conf = np.array([p.confidence for p in ps], dtype=float)
    correct = np.array([p.correct for p in ps], dtype=float)
    _, _, aurc = risk_coverage(preds)
    out = {
        "n": len(ps),
        "accuracy": accuracy(preds),
        "macro_f1": macro_f1(preds),
        "ece": ece(conf, correct),
        "brier": brier(conf, correct),
        "aurc": aurc,
        **abstention(preds),
        "mean_calls": float(np.mean([p.n_calls for p in preds])) if preds else float("nan"),
        "retries_per_call": (sum(p.n_retries for p in preds) / max(1, sum(p.n_calls for p in preds)))
        if preds else float("nan"),
        "mean_tokens": float(np.mean([p.prompt_tokens + p.completion_tokens for p in preds])) if preds else float("nan"),
        "error_rate": float(np.mean([p.errors > 0 for p in preds])) if preds else float("nan"),
    }
    if any(p.positions for p in preds):
        corr = error_correlation(preds)
        positions = [pos for p in preds for pos in p.positions]
        out.update({
            "violation_rate": float(np.mean([pos.violation is not None for pos in positions])),
            "overrule_rate": float(np.mean([pos.overruled for pos in positions])),
            "mean_rounds": float(np.mean([p.rounds for p in preds])),
            "mean_phi_r1": corr.get("mean_phi", float("nan")),
            **premature_consensus(preds),
            **flip_rates(preds),
        })
    return out
