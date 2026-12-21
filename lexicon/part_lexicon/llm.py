# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""Model calls for the lexicon stages, with an on-disk cache so a stopped stage resumes.

Two transports, as in the call layer the released data were made with:

- Ollama's native API (default): POST <ollama>/api/generate with
  {"model", "prompt", "stream": false, "think": false, "options": {"num_ctx": ...}, "format": <JSON schema>}.
  num_ctx is 8,192 for prompts under 12,000 characters, else the smallest of 16,384, 32,768, 65,536 that holds
  prompt/3 + 2,048 tokens. No temperature or other sampling option is sent: Ollama's (and the model's) defaults apply.
- An OpenAI-compatible server (--server URL): POST <server>/v1/chat/completions with
  {"model", "messages": [{"role": "user", "content": prompt}],
   "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": <JSON schema>}}}
  plus whatever --extra-body adds. The model name sent is --server-model, else the first id of GET /v1/models.
  A key in the environment variable PART_LEXICON_API_KEY is sent as "Authorization: Bearer <key>" (hosted APIs).

The cache file is <cache>/ollama/<tag>-<first 24 hex of sha256("ollama|<model>|<prompt>|schema=<schema JSON,
sorted keys>")>.json holding {"family", "model", "tag", "seconds", "prompt_sha256", "response"}. <model> is the name
the stage was given (e.g. gemma4:26b), whichever transport answered, so a stage resumes over earlier answers from
another server. A call is tried three times (waits of 10 and 20 s); an empty reply is an error and never cached; a
reply that is not JSON is removed from the cache and the call counts as failed.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

FAMILY = "ollama"  # the cache key's family field, kept so caches of the original call layer replay
OLLAMA_MAX_CTX = 65_536  # largest context window requested from Ollama, in tokens
OLLAMA_OUTPUT_TOKENS = 2_048  # room kept for the reply inside the window
OLLAMA_SHORT_CTX = 8_192  # window for prompts under 12,000 characters

CACHE = Path("lexicon-run/llm-cache")
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
SERVER_URL = ""
SERVER_MODEL: str | None = None
SERVER_FOR: str | None = None  # the one stage model a server without --server-model may answer for
EXTRA_BODY: dict = {}


def configure(
    cache: Path,
    ollama: str | None = None,
    server: str | None = None,
    server_model: str | None = None,
    extra_body: dict | None = None,
) -> None:
    global CACHE, OLLAMA_URL, SERVER_URL, SERVER_MODEL, SERVER_FOR, EXTRA_BODY
    CACHE = Path(cache)
    if ollama:
        OLLAMA_URL = ollama
    if "://" not in OLLAMA_URL:
        OLLAMA_URL = "http://" + OLLAMA_URL
    SERVER_URL = (server or "").rstrip("/")
    SERVER_MODEL = server_model
    SERVER_FOR = None
    EXTRA_BODY = dict(extra_body or {})


def ollama_body(prompt: str, model: str, schema: dict | None) -> dict:
    """The /api/generate request body."""
    body: dict = {"model": model, "prompt": prompt, "stream": False, "think": False}
    chars = len(prompt)
    body["options"] = {"num_ctx": OLLAMA_SHORT_CTX}
    if chars > 12_000:  # ~4k tokens plus the reply: past the short window
        need = chars // 3 + OLLAMA_OUTPUT_TOKENS  # 3 characters per token: a safe estimate
        if need > OLLAMA_MAX_CTX:
            raise ValueError(
                f"ollama: prompt of {chars} characters (~{need} tokens with the reply) exceeds the "
                f"{OLLAMA_MAX_CTX}-token context cap"
            )
        num_ctx = 16_384  # few distinct sizes: Ollama reloads the model whenever num_ctx changes
        while num_ctx < need:
            num_ctx *= 2
        body["options"] = {"num_ctx": num_ctx}
    if schema:
        body["format"] = schema
    return body


def server_body(prompt: str, model: str, schema: dict | None) -> dict:
    """The /v1/chat/completions request body (before --extra-body)."""
    body: dict = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema}}
    return body


def _call_server(prompt: str, model: str, timeout: int, schema: dict | None) -> str:
    import requests

    global SERVER_MODEL, SERVER_FOR
    if SERVER_FOR is None:
        SERVER_FOR = model
    elif model != SERVER_FOR:  # one server holds one model: a second family would silently get the first one's answers
        raise RuntimeError(
            f"--server answers for {SERVER_FOR!r} in this run, not {model!r}: run each model family separately "
            "(--only-model), each against its own server"
        )
    key = os.environ.get("PART_LEXICON_API_KEY")
    auth = {"headers": {"Authorization": f"Bearer {key}"}} if key else {}
    if not SERVER_MODEL:  # the one model the server holds (vLLM rejects any other name)
        r = requests.get(f"{SERVER_URL}/v1/models", timeout=30, **auth)
        r.raise_for_status()
        SERVER_MODEL = r.json()["data"][0]["id"]
    body = {**server_body(prompt, SERVER_MODEL, schema), **EXTRA_BODY}
    r = requests.post(f"{SERVER_URL}/v1/chat/completions", json=body, timeout=timeout, **auth)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def _call(prompt: str, model: str, timeout: int, schema: dict | None) -> str:
    import requests

    if SERVER_URL:
        return _call_server(prompt, model, timeout, schema)
    r = requests.post(f"{OLLAMA_URL}/api/generate", json=ollama_body(prompt, model, schema), timeout=timeout)
    r.raise_for_status()
    return r.json()["response"]


def cache_path(model: str, prompt: str, tag: str, schema: dict | None) -> Path:
    key_src = f"{FAMILY}|{model}|{prompt}"
    if schema:
        key_src += f"|schema={json.dumps(schema, sort_keys=True)}"
    return CACHE / FAMILY / f"{tag}-{hashlib.sha256(key_src.encode()).hexdigest()[:24]}.json"


def ask(prompt: str, tag: str, timeout: int = 900, retries: int = 2, *, model: str, schema: dict | None = None) -> str:
    """The model's reply text, from the cache when it holds one."""
    path = cache_path(model, prompt, tag, schema)
    if path.exists():
        try:
            return json.loads(path.read_text())["response"]
        except (ValueError, KeyError):  # a truncated or foreign file is a miss
            path.unlink(missing_ok=True)
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            t0 = time.time()
            resp = _call(prompt, model, timeout, schema)
            if not resp.strip():
                raise RuntimeError("empty reply")  # never cache empties
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.part")
            part.write_text(
                json.dumps(
                    {
                        "family": FAMILY,
                        "model": model,
                        "tag": tag,
                        "seconds": round(time.time() - t0, 1),
                        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        "response": resp,
                    },
                    ensure_ascii=False,
                )
            )
            part.replace(path)  # atomic: a killed run never leaves a half-written entry
            return resp
        except (ValueError, TypeError, KeyError) as e:
            if not isinstance(e, json.JSONDecodeError):  # a garbled reply is worth a retry; a bad input is not
                raise
            last = e
            if attempt < retries:
                time.sleep(10 * (attempt + 1))
        except Exception as e:  # noqa: BLE001 - network and server errors are retried
            last = e
            if attempt < retries:
                time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{FAMILY} failed for {tag}: {last}")


def ask_json(prompt: str, tag: str, schema: dict, model: str, timeout: int = 900):
    """The parsed JSON reply (the model is constrained to `schema`). An unparseable reply is removed from the cache,
    so a rerun asks again instead of replaying it."""
    reply = ask(prompt, tag, timeout, schema=schema, model=model)
    try:
        return json.loads(reply)
    except ValueError:
        cache_path(model, prompt, tag, schema).unlink(missing_ok=True)
        raise
