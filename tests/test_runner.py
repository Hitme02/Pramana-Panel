from dataclasses import replace
from pathlib import Path

from pramana_panel.conditions import get_condition
from pramana_panel.config import Config
from pramana_panel.llm import ModelConfig
from pramana_panel.results import read_predictions
from pramana_panel.runner import run_condition
from pramana_panel.schemas import Prediction


def _config(tmp_path: Path) -> Config:
    return Config(model=ModelConfig(provider="fake", name="fake"), concurrency=2,
                  cache_path=str(tmp_path / "cache.sqlite"), runs_dir=str(tmp_path / "runs"))


def test_resume_skips_only_items_made_with_the_current_settings(tmp_path: Path, toy_items, capsys):
    cfg, cot = _config(tmp_path), get_condition("cot")
    out = run_condition(cfg, cot, toy_items, "toy", progress=False)
    first = {p.item_id: p for p in read_predictions(out)}
    assert len(first) == len(toy_items) and all(p.fingerprint for p in first.values())

    run_condition(cfg, cot, toy_items, "toy")  # nothing changed: nothing to do
    assert f"resuming: {len(toy_items)} items already done, 0 to run" in capsys.readouterr().out

    hotter = replace(cfg, model=replace(cfg.model, temperature=0.9))
    run_condition(hotter, cot, toy_items, "toy")
    assert f"{len(toy_items)} predictions are out of date" in capsys.readouterr().out
    second = read_predictions(out)
    assert len(second) == len(toy_items)  # stale lines were moved out, not duplicated
    assert all(p.fingerprint != first[p.item_id].fingerprint for p in second)
    assert len(read_predictions(out / "predictions.stale.jsonl")) == len(toy_items)


def test_predictions_from_before_fingerprints_are_made_again_from_the_cache(tmp_path: Path, toy_items):
    cfg, cot = _config(tmp_path), get_condition("cot")
    out = run_condition(cfg, cot, toy_items, "toy", progress=False)
    file = out / "predictions.jsonl"
    legacy = [p.model_copy(update={"fingerprint": ""}) for p in read_predictions(out)]
    file.write_text("".join(p.model_dump_json() + "\n" for p in legacy))

    run_condition(cfg, cot, toy_items, "toy", progress=False)
    again = read_predictions(out)
    assert len(again) == len(toy_items) and all(p.fingerprint for p in again)
    assert all(p.n_cached == p.n_calls for p in again)  # unchanged prompts: no new model calls
    assert {p.item_id: p.label for p in again} == {p.item_id: p.label for p in legacy}


def test_an_item_written_twice_is_read_once(tmp_path: Path):
    def pred(label: str) -> str:
        return Prediction(item_id="i1", dataset="t", condition="c", gold="supported", label=label,
                          confidence=0.9).model_dump_json() + "\n"

    f = tmp_path / "predictions.jsonl"
    f.write_text(pred("contradicted") + pred("supported"))
    assert [p.label for p in read_predictions(f)] == ["supported"]


def test_predictions_for_items_no_longer_in_the_dataset_are_set_aside(tmp_path: Path, toy_items):
    cfg, cot = _config(tmp_path), get_condition("cot")
    out = run_condition(cfg, cot, toy_items, "toy", progress=False)
    kept = toy_items[:3]  # the dataset was resampled: the last items are gone
    run_condition(cfg, cot, kept, "toy", progress=False, dataset_ids={it.id for it in kept})
    assert sorted(p.item_id for p in read_predictions(out)) == sorted(it.id for it in kept)
    assert len(read_predictions(out / "predictions.stale.jsonl")) == len(toy_items) - 3

    other_split = toy_items[3:]  # still in the dataset, just not run now: left alone
    run_condition(cfg, cot, toy_items, "toy", progress=False)
    run_condition(cfg, cot, kept, "toy", progress=False, dataset_ids={it.id for it in toy_items})
    assert {it.id for it in other_split} <= {p.item_id for p in read_predictions(out)}


def test_ablations_reuse_the_full_panels_round_one(tmp_path: Path, toy_items):
    cfg = _config(tmp_path)
    full = {p.item_id: p for p in read_predictions(run_condition(cfg, get_condition("pramana"), toy_items, "toy",
                                                                 progress=False))}

    def round1(p: Prediction) -> dict:
        return {pos.member: pos.output for pos in p.positions if pos.round == 1}

    for name, n_members in [("pramana-majority", 4), ("pramana-minus-sabda", 3)]:
        out = run_condition(cfg, get_condition(name), toy_items, "toy", progress=False)
        for p in read_predictions(out):
            assert round1(p) == {m: o for m, o in round1(full[p.item_id]).items() if m in round1(p)}
            assert len(round1(p)) == n_members and p.n_cached >= n_members  # no new round-1 calls
    nosilent = read_predictions(run_condition(cfg, get_condition("pramana-nosilent"), toy_items, "toy",
                                              progress=False))
    assert all(p.n_cached == 0 for p in nosilent)  # its prompts differ, so its replies are its own
