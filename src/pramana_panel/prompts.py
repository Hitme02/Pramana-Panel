"""Versioned prompt templates, and the freeze that guards the test split.

Prompts live in prompts/<version>/ as Jinja templates. `pramana freeze` writes
the hash of every template to prompts/<version>/FROZEN.json; a test-split run
refuses to start unless the current hashes match it. Tune on dev, freeze, then test.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jinja2

PROMPTS_ROOT = Path(__file__).resolve().parents[2] / "prompts"


class PromptBook:
    def __init__(self, version: str = "v1", root: Path = PROMPTS_ROOT):
        self.dir = root / version
        if not self.dir.is_dir():
            raise FileNotFoundError(f"no prompt directory {self.dir}")
        self.version = version
        self._env = jinja2.Environment(
            loader=jinja2.FileSystemLoader(self.dir),
            undefined=jinja2.StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=False,
            autoescape=False,
        )

    def render(self, template: str, **kwargs) -> str:
        return self._env.get_template(template).render(**kwargs).strip() + "\n"

    def hashes(self) -> dict[str, str]:
        return {
            str(p.relative_to(self.dir)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(self.dir.rglob("*.j2"))
        }

    @property
    def _frozen_path(self) -> Path:
        return self.dir / "FROZEN.json"

    def freeze(self) -> Path:
        self._frozen_path.write_text(json.dumps(self.hashes(), indent=2) + "\n")
        return self._frozen_path

    def frozen_mismatches(self) -> list[str] | None:
        """None if never frozen; otherwise the templates that changed since the freeze."""
        if not self._frozen_path.exists():
            return None
        frozen = json.loads(self._frozen_path.read_text())
        now = self.hashes()
        return sorted(k for k in frozen.keys() | now.keys() if frozen.get(k) != now.get(k))
