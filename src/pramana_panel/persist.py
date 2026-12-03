"""Keep run state safe on machines that can vanish (Colab, Kaggle).

Work happens on fast local disk. `save` mirrors the LLM cache and run outputs to a
persistent folder (e.g. Google Drive); `restore` copies them back at the start of a
new session, and the runner resumes from there. The SQLite cache is copied with
SQLite's online-backup API, so a copy taken mid-run is still a consistent database.
"""

from __future__ import annotations

import shutil
import sqlite3
import threading
from contextlib import closing
from pathlib import Path


def _backup_db(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with closing(sqlite3.connect(src)) as s, closing(sqlite3.connect(tmp)) as d:
        s.backup(d)
    tmp.replace(dst)  # never leave a half-written database at dst


def _mirror(src: Path, dst: Path) -> int:
    """Copy files missing at dst, or newer at src. A newer file at dst is never overwritten,
    so restoring mid-session cannot roll back local progress. Returns the number copied."""
    if not src.exists():
        return 0
    copied = 0
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        target = dst / f.relative_to(src)
        st = f.stat()
        if target.exists():
            tt = target.stat()
            if tt.st_mtime > st.st_mtime + 1 or (abs(tt.st_mtime - st.st_mtime) <= 1 and tt.st_size == st.st_size):
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, target)
        copied += 1
    return copied


_LOCK = threading.Lock()  # autosave and explicit saves must not write the same files at once


def save(local: Path, remote: Path, cache_rel: str = "cache/llm_cache.sqlite", runs_rel: str = "runs") -> int:
    local, remote = Path(local), Path(remote)
    with _LOCK:
        _backup_db(local / cache_rel, remote / cache_rel)
        return _mirror(local / runs_rel, remote / runs_rel)


def restore(remote: Path, local: Path, cache_rel: str = "cache/llm_cache.sqlite", runs_rel: str = "runs") -> int:
    """Bring saved state back. Safe to repeat mid-session: never replaces newer local state."""
    remote, local = Path(remote), Path(local)
    with _LOCK:
        if not (local / cache_rel).exists():
            _backup_db(remote / cache_rel, local / cache_rel)
        return _mirror(remote / runs_rel, local / runs_rel)


def start_autosync(local: Path, remote: Path, minutes: float = 5, **kw) -> threading.Event:
    """Save every `minutes` in a daemon thread. Set the returned event to stop it."""
    stop = threading.Event()

    def loop():
        while not stop.wait(minutes * 60):
            try:
                save(local, remote, **kw)
            except Exception as e:  # a failed sync must never kill the run; the next one retries
                print(f"[autosync] {type(e).__name__}: {e}", flush=True)

    threading.Thread(target=loop, daemon=True, name="autosync").start()
    return stop
