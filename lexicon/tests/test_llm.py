# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""The call layer: request bodies, cache keys and files, retries; and, where the original call layer is importable,
the same bodies and cache paths as the original. Network calls are faked."""

from __future__ import annotations

import json

import pytest

from part_lexicon import llm

SCHEMA = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array"}}}


class Reply:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


@pytest.fixture
def posts(monkeypatch):
    import requests

    sent = []

    def post(url, json=None, timeout=None, headers=None):
        sent.append((url, json))
        if headers:
            sent.append(("headers", headers))
        if url.endswith("/api/generate"):
            return Reply({"response": '{"items": []}'})
        return Reply({"choices": [{"message": {"content": '{"items": [1]}'}}]})

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(requests, "get", lambda url, timeout=None, **kw: Reply({"data": [{"id": "served-model"}]}))
    monkeypatch.delenv("PART_LEXICON_API_KEY", raising=False)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    return sent


def test_ollama_body_and_context_sizes():
    short = llm.ollama_body("x" * 100, "gemma4:26b", SCHEMA)
    assert short == {
        "model": "gemma4:26b",
        "prompt": "x" * 100,
        "stream": False,
        "think": False,
        "options": {"num_ctx": 8192},
        "format": SCHEMA,
    }
    assert llm.ollama_body("x" * 12_001, "m", None)["options"] == {"num_ctx": 16_384}
    assert llm.ollama_body("x" * 60_000, "m", None)["options"] == {"num_ctx": 32_768}
    assert "format" not in llm.ollama_body("p", "m", None)
    with pytest.raises(ValueError):
        llm.ollama_body("x" * 200_000, "m", None)


def test_ask_json_posts_to_ollama_and_caches(tmp_path, posts):
    llm.configure(cache=tmp_path, ollama="127.0.0.1:9")
    assert llm.ask_json("prompt", "lex-screen2", SCHEMA, "gemma4:26b") == {"items": []}
    assert posts[0][0] == "http://127.0.0.1:9/api/generate"
    f = llm.cache_path("gemma4:26b", "prompt", "lex-screen2", SCHEMA)
    assert (
        f.parent == tmp_path / "ollama"
        and f.name.startswith("lex-screen2-")
        and len(f.stem) == len("lex-screen2-") + 24
    )
    saved = json.loads(f.read_text())
    assert set(saved) == {"family", "model", "tag", "seconds", "prompt_sha256", "response"}
    assert saved["family"] == "ollama" and saved["response"] == '{"items": []}'
    assert llm.ask_json("prompt", "lex-screen2", SCHEMA, "gemma4:26b") == {"items": []}
    assert len(posts) == 1  # the second answer came from the cache


def test_server_transport_and_extra_body(tmp_path, posts):
    llm.configure(cache=tmp_path, server="http://127.0.0.1:8/", extra_body={"temperature": 0})
    assert llm.ask_json("p", "lex-judge2", SCHEMA, "qwen3.6:35b-a3b") == {"items": [1]}
    url, body = posts[0]
    assert url == "http://127.0.0.1:8/v1/chat/completions"
    assert body == {
        "model": "served-model",
        "messages": [{"role": "user", "content": "p"}],
        "temperature": 0,
        "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": SCHEMA}},
    }
    # the cache key holds the stage's model name, not the served one
    assert llm.cache_path("qwen3.6:35b-a3b", "p", "lex-judge2", SCHEMA).exists()


def test_server_refuses_a_second_model_family(tmp_path, posts):
    llm.configure(cache=tmp_path, server="http://127.0.0.1:8")
    llm.ask_json("p", "lex-judge2", SCHEMA, "gemma4:26b")
    with pytest.raises(RuntimeError, match="run each model family separately"):
        llm.ask_json("q", "lex-judge2", SCHEMA, "mistral-small3.2:24b")
    assert len(posts) == 1


def test_api_key_goes_in_a_header_only(tmp_path, posts, monkeypatch):
    monkeypatch.setenv("PART_LEXICON_API_KEY", "k-test")
    llm.configure(cache=tmp_path, server="http://127.0.0.1:8", server_model="vendor/model")
    llm.ask_json("p", "lex-expand2", SCHEMA, "ling-3.1-flash")
    assert posts[1] == ("headers", {"Authorization": "Bearer k-test"})
    assert "k-test" not in json.dumps(posts[0]) and "k-test" not in "".join(
        p.read_text() for p in tmp_path.rglob("*.json")
    )


def test_bad_json_is_evicted_and_empty_replies_are_retried(tmp_path, monkeypatch):
    import requests

    replies = iter(["", "", "", "not json"])
    monkeypatch.setattr(requests, "post", lambda url, json=None, timeout=None: Reply({"response": next(replies)}))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    llm.configure(cache=tmp_path)
    with pytest.raises(RuntimeError, match="empty reply"):
        llm.ask_json("p", "t", SCHEMA, "m")
    assert not any(tmp_path.rglob("*.json"))
    with pytest.raises(ValueError):
        llm.ask_json("p", "t", SCHEMA, "m")
    assert not llm.cache_path("m", "p", "t", SCHEMA).exists()


# ---------------------------------------------------------------- against the original call layer


@pytest.fixture
def original_llm(monkeypatch, tmp_path):
    try:
        from toolkit.lib import llm as orig
    except ImportError:
        pytest.skip("the original call layer (toolkit.lib.llm) is not importable here")
    monkeypatch.setattr(orig, "CACHE", tmp_path / "orig")
    monkeypatch.setattr(orig, "SUBSTITUTE", {})
    return orig


@pytest.mark.parametrize("size", [100, 13_000, 70_000])
def test_same_ollama_request_and_cache_file_as_original(tmp_path, posts, original_llm, monkeypatch, size):
    prompt = "Judge these sentences. " + "x" * size
    monkeypatch.setattr(original_llm, "SERVER_URL", "")
    monkeypatch.setattr(original_llm, "OLLAMA_URL", "http://127.0.0.1:9")
    llm.configure(cache=tmp_path / "new", ollama="http://127.0.0.1:9")
    a = original_llm.ask_json("ollama", prompt, "lex-judge2", schema=SCHEMA, model="gemma4:26b", timeout=1800)
    b = llm.ask_json(prompt, "lex-judge2", schema=SCHEMA, model="gemma4:26b", timeout=1800)
    assert a == b and posts[0] == posts[1]
    fa, fb = next((tmp_path / "orig").rglob("*.json")), next((tmp_path / "new").rglob("*.json"))
    assert fa.relative_to(tmp_path / "orig") == fb.relative_to(tmp_path / "new")
    ja, jb = json.loads(fa.read_text()), json.loads(fb.read_text())
    ja.pop("seconds"), jb.pop("seconds")
    assert ja == jb


def test_same_server_request_as_original(tmp_path, posts, original_llm, monkeypatch):
    monkeypatch.setattr(original_llm, "SERVER_URL", "http://127.0.0.1:8")
    monkeypatch.setattr(original_llm, "_server_model", None)
    llm.configure(cache=tmp_path / "new", server="http://127.0.0.1:8")
    original_llm.ask_json("ollama", "p", "lex-expand2", schema=SCHEMA, model="glm-4.7-flash", timeout=1800)
    llm.ask_json("p", "lex-expand2", schema=SCHEMA, model="glm-4.7-flash", timeout=1800)
    assert posts[0] == posts[1]
    assert {p.name for p in (tmp_path / "orig").rglob("*.json")} == {p.name for p in (tmp_path / "new").rglob("*.json")}
