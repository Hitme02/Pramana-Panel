"""Run configuration, read from a TOML file (see configs/default.toml)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from .llm import ModelConfig


@dataclass(frozen=True)
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    max_rounds: int = 3
    sc_n: int = 10  # self-consistency samples when not matching a panel run
    debate_agents: int = 3
    debate_rounds: int = 2
    concurrency: int = 4
    cache_path: str = "cache/llm_cache.sqlite"
    runs_dir: str = "runs"
    prompt_version: str = "v1"

    @property
    def model_slug(self) -> str:
        return self.model.name.replace("/", "_").replace(":", "-")


def load_config(path: str | Path) -> Config:
    raw = tomllib.loads(Path(path).read_text())
    model = ModelConfig(**raw.get("model", {}))
    flat = {**raw.get("panel", {}), **raw.get("baselines", {}), **raw.get("run", {})}
    allowed = {f.name for f in fields(Config)} - {"model"}
    unknown = set(flat) - allowed
    if unknown:
        raise SystemExit(f"unknown config keys in {path}: {', '.join(sorted(unknown))}")
    return Config(model=model, **flat)
