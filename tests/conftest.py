from pathlib import Path

import pytest

from pramana_panel.data import read_items
from pramana_panel.llm import LLM, Cache, ModelConfig
from pramana_panel.prompts import PromptBook

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fake_llm(tmp_path):
    return LLM(ModelConfig(provider="fake", name="fake"), Cache(tmp_path / "cache.sqlite"))


@pytest.fixture
def prompts():
    return PromptBook("v1")


@pytest.fixture
def toy_items():
    return read_items(ROOT / "data" / "toy" / "toy.jsonl")
