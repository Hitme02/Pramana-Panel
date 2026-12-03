import sqlite3
from pathlib import Path

from pramana_panel.persist import restore, save
from pramana_panel.runner import _repair_jsonl, read_predictions
from pramana_panel.schemas import Prediction


def test_save_and_restore_roundtrip(tmp_path: Path):
    local, drive, fresh = tmp_path / "local", tmp_path / "drive", tmp_path / "fresh"
    (local / "cache").mkdir(parents=True)
    db = sqlite3.connect(local / "cache" / "llm_cache.sqlite")
    db.execute("CREATE TABLE calls (key TEXT)")
    db.execute("INSERT INTO calls VALUES ('k1')")
    db.commit()  # connection stays open, as during a live run
    run = local / "runs" / "m" / "d" / "pramana"
    (run / "traces").mkdir(parents=True)
    (run / "predictions.jsonl").write_text('{"a": 1}\n')
    (run / "traces" / "i1.jsonl").write_text("{}\n")

    assert save(local, drive) == 2
    assert save(local, drive) == 0  # unchanged files are not copied again
    assert restore(drive, fresh) == 2
    rows = sqlite3.connect(fresh / "cache" / "llm_cache.sqlite").execute("SELECT key FROM calls").fetchall()
    assert rows == [("k1",)]
    assert (fresh / "runs" / "m" / "d" / "pramana" / "predictions.jsonl").read_text() == '{"a": 1}\n'


def test_cut_off_prediction_line_is_dropped_and_repaired(tmp_path: Path):
    good = Prediction(item_id="i1", dataset="t", condition="c", gold="supported", label="supported",
                      confidence=0.9).model_dump_json()
    f = tmp_path / "predictions.jsonl"
    f.write_text(good + "\n" + good[:25])
    assert [p.item_id for p in read_predictions(f)] == ["i1"]
    _repair_jsonl(f)
    assert f.read_text() == good + "\n"


def test_restore_mid_session_never_rolls_back(tmp_path: Path):
    import os
    import time
    local, drive = tmp_path / "local", tmp_path / "drive"
    (local / "runs").mkdir(parents=True)
    (drive / "runs").mkdir(parents=True)
    (drive / "runs" / "p.jsonl").write_text("old\n")
    old = time.time() - 600
    os.utime(drive / "runs" / "p.jsonl", (old, old))
    (local / "runs" / "p.jsonl").write_text("old\nnew progress\n")
    (local / "cache").mkdir()
    sqlite3.connect(local / "cache" / "llm_cache.sqlite").execute("CREATE TABLE calls (key TEXT)")
    (drive / "cache").mkdir()
    sqlite3.connect(drive / "cache" / "llm_cache.sqlite").execute("CREATE TABLE stale (x)")
    assert restore(drive, local) == 0
    assert (local / "runs" / "p.jsonl").read_text() == "old\nnew progress\n"
    tables = sqlite3.connect(local / "cache" / "llm_cache.sqlite").execute(
        "SELECT name FROM sqlite_master").fetchall()
    assert tables == [("calls",)]


def test_notebook_side_imports_stay_light():
    """The notebook imports these in Colab's own process; LangGraph must not come with them."""
    import subprocess
    import sys
    code = ("import sys; import pramana_panel.results, pramana_panel.metrics, pramana_panel.data, "
            "pramana_panel.config, pramana_panel.persist; print('langgraph' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"


def test_concurrent_saves_do_not_collide(tmp_path: Path):
    import threading
    local, drive = tmp_path / "local", tmp_path / "drive"
    (local / "cache").mkdir(parents=True)
    db = sqlite3.connect(local / "cache" / "llm_cache.sqlite")
    db.execute("CREATE TABLE calls (key TEXT)")
    db.executemany("INSERT INTO calls VALUES (?)", [(str(i),) for i in range(5000)])
    db.commit()
    errors = []

    def go():
        try:
            save(local, drive)
        except Exception as e:  # pragma: no cover - the failure we guard against
            errors.append(e)

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert sqlite3.connect(drive / "cache" / "llm_cache.sqlite").execute("SELECT COUNT(*) FROM calls").fetchone() == (5000,)
