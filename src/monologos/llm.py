"""A small client for OpenAI-compatible chat endpoints, used by the generator, the wording and judge steps and the
optional council checker. The inference path (`monologos predict`) never calls it.

Configuration (environment):
  MONOLOGOS_LLM_BASE_URL  endpoint base, default http://localhost:11434/v1 (Ollama); any OpenAI-compatible server works
                          (vLLM, llama.cpp server, LM Studio, a hosted provider)
  MONOLOGOS_LLM_API_KEY   bearer token, if the server needs one
  MONOLOGOS_LLM_MODEL     model used when a call names none
  MONOLOGOS_LLM_CACHE     a folder: replies are stored by request hash, so an interrupted run resumes without
                          asking again (off when unset)

Every call is deterministic in intent: temperature 0, the JSON schema sent as a structured-output constraint.
The first argument of ask_json/ask_many is a backend label kept for compatibility with the original scripts
("ollama"); the endpoint comes from the environment."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def _base() -> str:
    return os.environ.get("MONOLOGOS_LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/")


def _model(model: str | None) -> str:
    m = model or os.environ.get("MONOLOGOS_LLM_MODEL")
    if not m:
        raise ValueError("no model: pass model= or set MONOLOGOS_LLM_MODEL")
    return m


def _post(body: dict, timeout: float) -> dict:
    cache = os.environ.get("MONOLOGOS_LLM_CACHE")
    key = hashlib.sha256(json.dumps([_base(), body], sort_keys=True).encode()).hexdigest()
    path = Path(cache) / key[:2] / f"{key}.json" if cache else None
    if path is not None and path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    headers = {"Content-Type": "application/json"}
    if os.environ.get("MONOLOGOS_LLM_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['MONOLOGOS_LLM_API_KEY']}"
    try:
        r = requests.post(f"{_base()}/chat/completions", json=body, headers=headers, timeout=timeout)
    except requests.ConnectionError as e:  # same type, so callers that retry or count failures still see it
        raise requests.ConnectionError(
            f"no LLM server answers at {_base()}: start one (Ollama by default) or set MONOLOGOS_LLM_BASE_URL"
        ) from e
    r.raise_for_status()
    out = r.json()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")  # one per writer: ask_many threads
        tmp.write_text(json.dumps(out), encoding="utf-8")
        tmp.replace(path)
    return out


def _body(prompt: str, model: str | None, schema: dict | None, system: str | None) -> dict:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    body: dict = {"model": _model(model), "messages": msgs, "temperature": 0}
    if schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "reply", "schema": schema},
        }
    return body


def parse_json(text: str):
    """The first JSON object or array in a reply (code fences and surrounding prose allowed)."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except ValueError:
        dec = json.JSONDecoder()
        for m in re.finditer(r"[\[{]", text):  # the first bracket where a whole JSON value starts
            try:
                return dec.raw_decode(text, m.start())[0]
            except ValueError:
                continue
        raise


def ask(
    prompt: str,
    *,
    model: str | None = None,
    schema: dict | None = None,
    system: str | None = None,
    timeout: float = 600,
) -> str:
    """The reply text of one chat call."""
    return _post(_body(prompt, model, schema, system), timeout)["choices"][0]["message"]["content"]


def ask_json(
    backend: str,
    prompt: str,
    tag: str = "",
    schema: dict | None = None,
    *,
    model: str | None = None,
    system: str | None = None,
    timeout: float = 600,
):
    """The parsed JSON reply; asks once more, with a reminder, when the reply does not parse. `backend` and `tag` are
    labels (kept from the original call sites)."""
    del backend, tag
    try:
        return parse_json(ask(prompt, model=model, schema=schema, system=system, timeout=timeout))
    except ValueError:
        return parse_json(
            ask(
                prompt + "\n\nYour previous reply was not valid JSON. Return ONLY the JSON.",
                model=model,
                schema=schema,
                system=system,
                timeout=timeout,
            )
        )


def ask_many(
    backend: str,
    prompts: list[str],
    tag: str = "",
    workers: int = 3,
    parse: bool = False,
    **kw,
) -> list:
    """Independent calls in parallel: results in prompt order, None where a call failed (reported on stderr)."""

    def one(p: str):
        try:
            return ask_json(backend, p, tag, **kw) if parse else ask(p, **kw)
        except Exception as e:
            print(f"llm: {tag}: {type(e).__name__}: {str(e)[:200]}", file=sys.stderr)
            return None

    with ThreadPoolExecutor(max(1, workers)) as ex:
        return list(ex.map(one, prompts))


def choose(
    model: str,
    prompt: str,
    choices: list[str],
    *,
    system: str | None = None,
    timeout: float = 300,
    num_ctx: int | None = None,
    top: int = 10,
) -> dict[str, float]:
    """The model's probability of each single-letter option, from the token log-probabilities of its pick
    (normalised over the listed letters); the pick itself with probability 1 when the server returns none.
    `num_ctx` is accepted for compatibility and ignored (set the context size on the server)."""
    del num_ctx
    if not choices or any(len(c) != 1 or not c.isupper() for c in choices):
        raise ValueError("choices must be single capital letters")
    schema = {
        "type": "object",
        "properties": {"choice": {"type": "string", "enum": choices}},
        "required": ["choice"],
    }
    body = {
        **_body(prompt, model, schema, system),
        "logprobs": True,
        "top_logprobs": top,
    }
    ch = _post(body, timeout)["choices"][0]
    picked = parse_json(ch["message"]["content"])["choice"]
    if picked not in choices:
        raise ValueError(f"the model chose {picked!r}, not one of {choices}")
    for t in (ch.get("logprobs") or {}).get("content") or []:
        if t["token"].strip().strip('"') == picked:
            alts: dict[str, float] = {}
            for a in t.get("top_logprobs") or []:
                c = a["token"].strip().strip('"')
                if c in choices:
                    alts[c] = alts.get(c, 0.0) + math.exp(a["logprob"])
            z = sum(alts.values())
            if z:
                return {c: alts.get(c, 0.0) / z for c in choices}
            break  # no listed alternative is a choice: the pick alone
    return {c: float(c == picked) for c in choices}
