import math

import numpy as np

from pramana_panel.baselines import vote
from pramana_panel.metrics import (abstention, accuracy, brier, ece, error_correlation, flip_rates, macro_f1,
                                   premature_consensus, risk_coverage)
from pramana_panel.schemas import Position, Prediction
from pramana_panel.stats import cohen_kappa, mcnemar_exact, paired_bootstrap


def pred(i, gold, label, conf=0.8, positions=()):
    return Prediction(item_id=str(i), dataset="t", condition="c", gold=gold, label=label, confidence=conf,
                      positions=list(positions))


def test_accuracy_and_macro_f1():
    ps = [pred(1, "supported", "supported"), pred(2, "supported", "contradicted"),
          pred(3, "contradicted", "contradicted"), pred(4, "insufficient", "insufficient")]
    assert accuracy(ps) == 0.75
    # supported F1 = 2/3, contradicted F1 = 2/3, insufficient F1 = 1
    assert math.isclose(macro_f1(ps), (2 / 3 + 2 / 3 + 1) / 3)


def test_ece_and_brier():
    conf = np.array([0.9, 0.9, 0.2, 0.2])
    correct = np.array([1.0, 0.0, 0.0, 0.0])
    assert math.isclose(ece(conf, correct, n_bins=10), 0.5 * 0.4 + 0.5 * 0.2)
    assert math.isclose(brier(conf, correct), (0.01 + 0.81 + 0.04 + 0.04) / 4)


def test_abstention_precision_recall():
    ps = [pred(1, "insufficient", "insufficient"), pred(2, "supported", "insufficient"),
          pred(3, "insufficient", "supported"), pred(4, "supported", "supported")]
    a = abstention(ps)
    assert a["abstain_precision"] == 0.5 and a["abstain_recall"] == 0.5


def test_risk_coverage_orders_by_confidence():
    ps = [pred(1, "supported", "supported", 0.9), pred(2, "supported", "contradicted", 0.5),
          pred(3, "supported", "insufficient", 0.7)]
    cov, risk, aurc = risk_coverage(ps)
    assert list(cov) == [1 / 3, 2 / 3] and list(risk) == [0.0, 0.5] and aurc == 0.25


def P(member, rnd, verdict):
    return Position(member=member, role=member, round=rnd, verdict=verdict, confidence=0.8)


def test_error_correlation_identical_vs_opposite():
    ps = [pred(i, "supported", "supported", positions=[P("a", 1, v), P("b", 1, v), P("c", 1, w)])
          for i, (v, w) in enumerate([("SUPPORT", "REFUTE"), ("REFUTE", "SUPPORT"), ("SUPPORT", "REFUTE")])]
    pairs = error_correlation(ps)["pairs"]
    assert math.isclose(pairs["a~b"]["phi"], 1.0)
    assert math.isclose(pairs["a~c"]["phi"], -1.0)


def test_premature_consensus_and_flips():
    ps = [
        pred(1, "supported", "contradicted", positions=[P("a", 1, "REFUTE"), P("b", 1, "REFUTE"), P("c", 1, "SILENT")]),
        pred(2, "supported", "supported", positions=[P("a", 1, "SUPPORT"), P("b", 1, "REFUTE"),
                                                     P("a", 2, "SUPPORT"), P("b", 2, "SUPPORT")]),
    ]
    pc = premature_consensus(ps)
    assert pc["round1_consensus_rate"] == 0.5 and pc["premature_consensus_rate"] == 0.5
    fr = flip_rates(ps)
    assert fr["member_trajectories"] == 2 and fr["wrong_to_right"] == 0.5 and fr["right_to_wrong"] == 0.0


def test_mixed_member_scored_against_mixed_gold():
    ps = [pred(i, "mixed", "mixed", positions=[P("a", 1, "MIXED"), P("b", 1, "SUPPORT")]) for i in range(3)]
    pc = premature_consensus(ps)
    assert pc["round1_consensus_rate"] == 0.0
    ps2 = [pred(1, "mixed", "mixed", positions=[P("a", 1, "MIXED"), P("b", 1, "MIXED")])]
    assert premature_consensus(ps2)["premature_consensus_rate"] == 0.0


def test_vote_tie_breaks_on_confidence():
    samples = [{"label": "supported", "confidence": 0.6}, {"label": "contradicted", "confidence": 0.9}]
    assert vote(samples) == ("contradicted", 0.5)
    assert vote([{"label": None, "confidence": 0}]) == ("insufficient", 0.0)


def test_mcnemar_exact():
    a = [True] * 10 + [False] * 2
    b = [False] * 10 + [True] * 2
    r = mcnemar_exact(a, b)
    assert r["only_a_correct"] == 10 and r["only_b_correct"] == 2
    assert math.isclose(r["p_value"], 2 * sum(math.comb(12, i) for i in range(3)) / 2**12)


def test_cohen_kappa_textbook():
    # 50 items: both yes 20, both no 15, A yes/B no 5, A no/B yes 10 -> kappa = 0.4
    x = ["y"] * 20 + ["n"] * 15 + ["y"] * 5 + ["n"] * 10
    y = ["y"] * 20 + ["n"] * 15 + ["n"] * 5 + ["y"] * 10
    assert math.isclose(cohen_kappa(x, y), 0.4)


def test_paired_bootstrap_is_deterministic_and_centered():
    a = np.array([1, 1, 1, 0] * 25)
    b = np.array([1, 0, 0, 0] * 25)
    r1, r2 = paired_bootstrap(a, b, seed=1, n_boot=2000), paired_bootstrap(a, b, seed=1, n_boot=2000)
    assert r1 == r2 and math.isclose(r1["diff"], 0.5) and r1["ci95"][0] > 0
