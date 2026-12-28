"""Unit tests for ChatClient.detokenize across server response shapes. Offline,
no API key needed -- separate from the live capability suites in mcs/suites."""

import pytest

from mcs import client as client_mod
from mcs.client import ChatClient
from mcs.config import Config


class _Resp:
    ok = True
    status_code = 200

    def __init__(self, body):
        self._body = body
        self.text = str(body)

    def json(self):
        return self._body


def _client(monkeypatch, body):
    """A ChatClient whose POSTs return ``body``; the sent requests are collected
    in the returned list."""
    sent = []

    def fake_post(url, headers=None, json=None, stream=False, timeout=None):
        sent.append((url, json))
        return _Resp(body)

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    config = Config(
        api_base="https://example/v1", api_key="k", model="m", timeout=5, rate_limit=0
    )
    return ChatClient(config), sent


def test_reads_vllm_shape(monkeypatch):
    client, _ = _client(monkeypatch, {"prompt": "<s>Paris"})
    assert client.detokenize([1, 2]) == "<s>Paris"


def test_reads_sglang_shape(monkeypatch):
    client, _ = _client(monkeypatch, {"text": "<s>Paris"})
    assert client.detokenize([1, 2]) == "<s>Paris"


def test_asks_for_special_tokens(monkeypatch):
    # SGLang strips special tokens by default, which would turn the BOS into "".
    client, sent = _client(monkeypatch, {"text": "<s>"})
    client.detokenize([1])
    url, body = sent[0]
    assert url == "https://example/v1/detokenize"
    assert body == {"model": "m", "tokens": [1], "skip_special_tokens": False}


def test_unknown_shape_is_named(monkeypatch):
    client, _ = _client(monkeypatch, {"output": "x"})
    with pytest.raises(ValueError, match="neither 'prompt' nor 'text'"):
        client.detokenize([1])
