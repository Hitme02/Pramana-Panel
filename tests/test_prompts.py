import itertools

import pytest

from pramana_panel.cli import prompt_lengths
from pramana_panel.conditions import CONDITIONS, ROLES
from pramana_panel.prompts import PromptBook
from pramana_panel.schemas import Position


@pytest.mark.parametrize("role", sorted(ROLES))
def test_member_prompts_render_in_all_variants(prompts, role):
    for allow_silent, independence in itertools.product([True, False], repeat=2):
        text = prompts.render(ROLES[role].prompt, allow_silent=allow_silent, independence=independence)
        assert ("SILENT" in text) == allow_silent, f"{role}: SILENT must be mentioned iff allowed"


def test_silent_removed_from_task_when_disallowed(prompts, toy_items):
    on = prompts.render("member_turn.md.j2", item=toy_items[0], round=1, max_rounds=3, own=None, peers=None,
                        notes=[], allow_silent=True)
    off = prompts.render("member_turn.md.j2", item=toy_items[0], round=1, max_rounds=3, own=None, peers=None,
                         notes=[], allow_silent=False)
    assert "SILENT" in on and "SILENT" not in off


def test_later_round_shows_peers_and_notes(prompts, toy_items):
    peer = {"display": "Śabda (testimony)", "verdict": "REFUTE", "confidence": 0.6, "evidence_ids": ["S2"],
            "basis": "the newsletter is not āpta"}
    text = prompts.render("member_turn.md.j2", item=toy_items[1], round=2, max_rounds=3,
                          own={**peer, "display": "me", "verdict": "SUPPORT"}, peers=[peer],
                          notes=["re-read S1"], allow_silent=True)
    assert "Śabda (testimony): REFUTE" in text and "re-read S1" in text and "[S1]" in text


def test_empty_packet_is_stated(prompts, toy_items):
    text = prompts.render("baselines/cot_user.md.j2", item=toy_items[4])
    assert "No evidence packet" in text


def test_prompt_lengths_are_matched():
    lengths = prompt_lengths("v1")
    base = lengths["pramana"]
    for family, n in lengths.items():
        assert abs(n - base) / base <= 0.15, f"{family} prompts differ from pramana by more than 15%: {lengths}"


def test_freeze_detects_edits(tmp_path):
    (tmp_path / "v9").mkdir()
    (tmp_path / "v9" / "a.md.j2").write_text("one")
    book = PromptBook("v9", root=tmp_path)
    assert book.frozen_mismatches() is None
    book.freeze()
    assert book.frozen_mismatches() == []
    (tmp_path / "v9" / "a.md.j2").write_text("two")
    assert book.frozen_mismatches() == ["a.md.j2"]


def test_mixed_offered_in_every_condition(prompts, toy_items):
    for allow_silent in (True, False):
        task = prompts.render("member_turn.md.j2", item=toy_items[2], round=1, max_rounds=3, own=None, peers=None,
                              notes=[], allow_silent=allow_silent)
        assert "MIXED if on your grounds one part of the claim holds" in task
    for role in ROLES.values():
        text = prompts.render(role.prompt, allow_silent=False, independence=False)
        assert "SUPPORT, REFUTE or MIXED" in text, role.name


def test_run_concurrency_flag_overrides_config(tmp_path, monkeypatch):
    import pramana_panel.cli as cli
    seen = {}
    monkeypatch.setattr(cli, "run_condition", lambda cfg, *a, **k: seen.setdefault("c", cfg.concurrency) or tmp_path)
    cli.main(["run", "--config", "configs/fake.toml", "--items", "data/toy/toy.jsonl", "--condition", "cot",
              "--split", "dev", "--concurrency", "9"])
    assert seen["c"] == 9
