"""LLM access: an OpenAI-compatible client, a SQLite response cache, and a fake model.

Any server that speaks the OpenAI chat API works here: Ollama, vLLM, LM Studio,
llama.cpp server, OpenRouter. Raw reply text is cached, keyed by a hash of the
full request plus a caller-supplied nonce, so re-runs and crashed runs never
pay for the same call twice, and parsing changes never need new calls.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ValidationError


@dataclass(frozen=True)
class ModelConfig:
    provider: str = "openai"  # "openai" (any compatible server) or "fake"
    name: str = "qwen2.5:14b"
    base_url: str | None = "http://localhost:11434/v1"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.7
    max_tokens: int = 1500
    seed: int = 13
    structured_output: str = "json_schema"  # "json_schema", "json_object" or "none"
    parse_retries: int = 1
    timeout: float = 180.0
    context_window: int | None = None  # set to the server's window; calls that fill it are errors


class Cache:
    """Thread-safe SQLite store of raw replies."""

    def __init__(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS calls ("
                "key TEXT PRIMARY KEY, model TEXT, request TEXT, response TEXT, "
                "prompt_tokens INTEGER, completion_tokens INTEGER, created REAL)"
            )
            self._db.commit()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._db.execute(
                "SELECT request, response, prompt_tokens, completion_tokens FROM calls WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        return {"request": json.loads(row[0]), "text": row[1], "prompt_tokens": row[2], "completion_tokens": row[3]}

    def put(self, key: str, model: str, request: dict, text: str, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO calls VALUES (?, ?, ?, ?, ?, ?, ?)",
                (key, model, json.dumps(request, ensure_ascii=False), text, prompt_tokens, completion_tokens, time.time()),
            )
            self._db.commit()


@dataclass
class CallResult:
    nonce: str
    key: str
    text: str
    parsed: BaseModel | None
    error: str | None
    cached: bool
    attempts: int
    prompt_tokens: int
    completion_tokens: int


def _hash(obj: object) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def parse_reply(text: str, schema: type[BaseModel], context: dict | None = None) -> BaseModel:
    """Validate a reply against the schema, tolerating <think> blocks and ``` fences."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match is None:
        raise ValueError("reply contains no JSON object")
    return schema.model_validate_json(match.group(0), context=context)


def request_schema(schema: type[BaseModel], context: dict | None = None) -> dict:
    """The JSON schema sent for constrained decoding.

    Every field is required, so the decoder cannot skip one (Python still parses leniently).
    With a known packet, snippet IDs are limited to the packet's IDs, Śabda must rate at least
    one source, and an empty packet allows no citations at all.
    """
    js = copy.deepcopy(schema.model_json_schema())
    ids = (context or {}).get("snippet_ids")
    for obj in [js, *js.get("$defs", {}).values()]:
        props = obj.get("properties", {})
        if props:
            obj["required"] = list(props)
        if ids is None:
            continue
        for name, prop in props.items():
            if name == "snippet_id" and ids:
                prop["enum"] = list(ids)
            elif name in ("evidence_ids", "snippet_ids"):
                if ids:
                    prop["items"] = {"type": "string", "enum": list(ids)}
                else:
                    prop["maxItems"] = 0
    if ids is not None:
        for name in ("observations", "source_ratings"):
            prop = js.get("properties", {}).get(name)
            if prop is not None:
                if not ids:
                    prop["maxItems"] = 0
                elif name == "source_ratings":
                    prop["minItems"] = 1
    return js


def describe_error(e: Exception) -> str:
    """A short, model-readable error: field path and message, without echoing the whole reply."""
    if isinstance(e, ValidationError):
        parts = []
        for err in e.errors(include_url=False, include_input=False):
            loc = ".".join(str(x) for x in err["loc"])
            parts.append(f"{loc}: {err['msg']}" if loc else err["msg"])
        return "; ".join(parts)[:1500]
    return f"{e}"[:1500]


class LLM:
    def __init__(self, cfg: ModelConfig, cache: Cache):
        self.cfg = cfg
        self.cache = cache
        self._client = None
        if cfg.provider == "openai":
            from openai import OpenAI

            self._client = OpenAI(
                base_url=cfg.base_url,
                api_key=os.environ.get(cfg.api_key_env, "not-needed"),
                timeout=cfg.timeout,
            )
        elif cfg.provider != "fake":
            raise ValueError(f"unknown provider {cfg.provider!r}")

    def complete(
        self,
        system: str,
        user: str,
        schema: type[BaseModel],
        *,
        nonce: str,
        temperature: float | None = None,
        context: dict | None = None,
    ) -> CallResult:
        """One logical call. Retries with the validation error if the reply does not parse.

        `nonce` names the caller (e.g. "pramana/sabda/r2"). It enters both the cache key
        and the sampling seed, so members with identical prompts still draw independent samples.
        `context` is passed to the schema's validators (e.g. the packet's snippet IDs).
        """
        if self.cfg.structured_output != "json_schema":
            user += "\n\nReply with JSON that matches this schema:\n" + json.dumps(request_schema(schema, context))
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt_tokens = completion_tokens = 0
        error: str | None = None
        all_cached = True
        for attempt in range(1, self.cfg.parse_retries + 2):
            key, text, cached, pt, ct = self._raw(messages, schema, nonce, temperature, context)
            all_cached &= cached
            prompt_tokens += pt
            completion_tokens += ct
            if self.cfg.context_window and pt + ct >= 0.98 * self.cfg.context_window:
                # Servers such as Ollama silently drop the start of an over-long prompt (the role
                # instructions), so a full window means the reply cannot be trusted.
                error = f"context window full ({pt}+{ct} of {self.cfg.context_window} tokens); prompt likely truncated"
                return CallResult(nonce, key, text, None, error, all_cached, attempt, prompt_tokens, completion_tokens)
            try:
                parsed = parse_reply(text, schema, context)
                return CallResult(nonce, key, text, parsed, None, all_cached, attempt, prompt_tokens, completion_tokens)
            except (ValidationError, ValueError) as e:
                error = describe_error(e)
                messages = messages + [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"That reply was not accepted: {error}. "
                     "Reply again with only the corrected JSON object."},
                ]
        return CallResult(nonce, key, text, None, error, all_cached, attempt, prompt_tokens, completion_tokens)

    def _raw(self, messages: list[dict], schema: type[BaseModel], nonce: str, temperature: float | None,
             context: dict | None = None):
        cfg = self.cfg
        request: dict = {
            "model": cfg.name,
            "messages": messages,
            "temperature": cfg.temperature if temperature is None else temperature,
            "max_tokens": cfg.max_tokens,
            "seed": (cfg.seed + int(_hash(nonce)[:8], 16)) % 2**31,
        }
        if cfg.structured_output == "json_schema":
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": request_schema(schema, context)},
            }
        elif cfg.structured_output == "json_object":
            request["response_format"] = {"type": "json_object"}
        key = _hash({"provider": cfg.provider, "nonce": nonce, **request})

        hit = self.cache.get(key)
        if hit is not None:
            return key, hit["text"], True, hit["prompt_tokens"], hit["completion_tokens"]

        if self._client is None:
            text = json.dumps(fake_reply(schema, random.Random(key), context))
            pt, ct = len(json.dumps(messages)) // 4, len(text) // 4
        else:
            resp = self._client.chat.completions.create(**request)
            text = resp.choices[0].message.content or ""
            pt = resp.usage.prompt_tokens if resp.usage else 0
            ct = resp.usage.completion_tokens if resp.usage else 0
        self.cache.put(key, cfg.name, request, text, pt, ct)
        return key, text, False, pt, ct


@dataclass
class Recorder:
    """A per-item view of an LLM that logs every call (thread-safe; members run in parallel)."""

    llm: LLM
    calls: list[CallResult] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def complete(self, *args, **kwargs) -> CallResult:
        result = self.llm.complete(*args, **kwargs)
        with self._lock:
            self.calls.append(result)
        return result

    @property
    def n_calls(self) -> int:
        return len(self.calls)

    @property
    def n_cached(self) -> int:
        return sum(c.cached for c in self.calls)

    @property
    def n_retries(self) -> int:
        return sum(c.attempts - 1 for c in self.calls)

    @property
    def prompt_tokens(self) -> int:
        return sum(c.prompt_tokens for c in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum(c.completion_tokens for c in self.calls)


# --- fake model --------------------------------------------------------------


def fake_reply(schema: type[BaseModel], rng: random.Random, context: dict | None = None) -> dict:
    """A random reply that passes the schema and its validators, for smoke tests without a model server."""
    ids = (context or {}).get("snippet_ids")
    for _ in range(500):
        candidate = fake_instance(schema, rng, ids)
        try:
            schema.model_validate(candidate, context=context)
            return candidate
        except ValidationError:
            continue
    raise RuntimeError(f"fake model could not produce a valid {schema.__name__}")


def fake_instance(schema: type[BaseModel], rng: random.Random, ids: list[str] | None = None) -> dict:
    out = {}
    for name, f in schema.model_fields.items():
        out[name] = _fake_value(f.annotation, rng, name, ids)
    if out.get("decision") == "nirnaya" and out.get("verdict") is None:
        out["verdict"] = "supported"
    if "source_ratings" in out and ids is not None:  # one rating per source; here, a random split of the IDs
        shuffled = rng.sample(ids, len(ids))
        cut = rng.randint(0, len(shuffled))
        groups = [g for g in (shuffled[:cut], shuffled[cut:]) if g]
        out["source_ratings"] = [{**_fake_value(_rating_type(schema), rng, "rating", ids), "snippet_ids": g}
                                 for g in groups]
    return out


def _rating_type(schema: type[BaseModel]):
    return typing.get_args(schema.model_fields["source_ratings"].annotation)[0]


def _fake_value(tp, rng: random.Random, name: str, ids: list[str] | None = None):
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if ids is not None and name in ("snippet_id", "evidence_ids", "snippet_ids"):
        if name == "snippet_id":
            return rng.choice(ids) if ids else "none"
        return rng.sample(ids, rng.randint(0, len(ids)))
    if origin is typing.Literal:
        return rng.choice(args)
    if origin in (typing.Union, types.UnionType):
        options = [a for a in args if a is not type(None)]
        return _fake_value(rng.choice(options), rng, name, ids)
    if origin is list:
        if ids == [] and name == "observations":
            return []
        return [_fake_value(args[0], rng, name, ids) for _ in range(rng.randint(0, 2))]
    if isinstance(tp, type) and issubclass(tp, BaseModel):
        return fake_instance(tp, rng, ids)
    if tp is float:
        return round(rng.uniform(0.3, 0.95), 2)
    if tp is bool:
        return rng.random() < 0.6
    if tp is int:
        return rng.randint(0, 3)
    return f"fake {name}"
