"""Unit tests for ChatClient.prompt_token_ids on both server shapes. Offline,
no API key needed -- separate from the live capability suites in mcs/suites."""

import pytest

from mcs import client as client_mod
from mcs.client import ApiError, ChatClient
from mcs.config import Config

_VOCAB = {"The": 10, " capital": 11, " of": 12}


class _Resp:
    ok = True
    status_code = 200
    text = "{}"

    def __init__(self, body):
        self._body = body

    def json(self):
        return self._body


def _client(monkeypatch, completion_choice):
    """A ChatClient whose /completions returns ``completion_choice`` (a dict, or a
    function of the request body) and whose /tokenize looks strings up in _VOCAB."""
    sent = []

    def fake_post(url, headers=None, json=None, stream=False, timeout=None):
        sent.append((url.rsplit("/", 1)[-1], json))
        if url.endswith("/tokenize"):
            return _Resp({"tokens": [_VOCAB[json["prompt"]]]})
        choice = completion_choice(json) if callable(completion_choice) else None
        return _Resp({"choices": [choice or completion_choice]})

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    config = Config(
        api_base="https://example/v1", api_key="k", model="m", timeout=5, rate_limit=0
    )
    return ChatClient(config), sent


def test_vllm_prompt_logprobs(monkeypatch):
    choice = {"prompt_logprobs": [None, {"10": {}}, {"11": {}}]}
    client, sent = _client(monkeypatch, choice)
    assert client.prompt_token_ids("The capital") == [None, 10, 11]
    assert [path for path, _ in sent] == ["completions"]


def test_falls_back_to_echo(monkeypatch):
    def choice(body):
        if body.get("echo"):
            return {"logprobs": {"tokens": ["<s>", "The", " capital", " of", " x"]}}
        return {"text": " "}

    client, sent = _client(monkeypatch, choice)
    assert client.prompt_token_ids("The capital of", n=4) == [None, 10, 11, 12]
    echo_body = sent[1][1]
    assert echo_body["echo"] is True and echo_body["logprobs"] == 1
    assert "add_special_tokens" not in echo_body
    assert all(b["add_special_tokens"] is False for p, b in sent if p == "tokenize")


def test_neither_available_raises(monkeypatch):
    client, _ = _client(monkeypatch, {"text": " ", "logprobs": None})
    with pytest.raises(ApiError, match="no echoed prompt tokens"):
        client.prompt_token_ids("The capital")
