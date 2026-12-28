"""Unit tests for --enable-thinking / MCS_ENABLE_THINKING. Offline, no API key
needed -- separate from the live capability suites in mcs/suites."""

import pytest

from mcs import client as client_mod
from mcs.client import ChatClient
from mcs.config import Config

_MESSAGES = [{"role": "user", "content": "hi"}]


class _Resp:
    ok = True
    status_code = 200
    text = "{}"

    def json(self):
        return {"tokens": [1, 2]}


def _client(monkeypatch, enable_thinking):
    """A ChatClient with POSTs stubbed out; the sent (url, body) pairs are
    collected in the returned list."""
    sent = []

    def fake_post(url, headers=None, json=None, stream=False, timeout=None):
        sent.append((url, json))
        return _Resp()

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    config = Config(
        api_base="https://example/v1",
        api_key="k",
        model="m",
        timeout=5,
        rate_limit=0,
        enable_thinking=enable_thinking,
    )
    return ChatClient(config), sent


def test_off_by_default_sends_no_kwargs(monkeypatch):
    client, sent = _client(monkeypatch, enable_thinking=False)
    client.chat(_MESSAGES)
    client.tokenize_chat(_MESSAGES)
    assert all("chat_template_kwargs" not in body for _, body in sent)


def test_chat_sends_enable_thinking(monkeypatch):
    client, sent = _client(monkeypatch, enable_thinking=True)
    client.chat(_MESSAGES)
    assert sent[0][1]["chat_template_kwargs"] == {"enable_thinking": True}


def test_tokenize_chat_matches_chat(monkeypatch):
    client, sent = _client(monkeypatch, enable_thinking=True)
    client.tokenize_chat(_MESSAGES)
    url, body = sent[0]
    assert url.endswith("/tokenize")
    assert body["chat_template_kwargs"] == {"enable_thinking": True}


def test_raw_payload_gets_it_without_mutation(monkeypatch):
    client, sent = _client(monkeypatch, enable_thinking=True)
    payload = {"model": "m", "messages": _MESSAGES}
    client.raw(payload)
    assert sent[0][1]["chat_template_kwargs"] == {"enable_thinking": True}
    assert "chat_template_kwargs" not in payload


def test_check_own_value_wins_and_other_kwargs_stay(monkeypatch):
    client, sent = _client(monkeypatch, enable_thinking=True)
    client.chat(
        _MESSAGES,
        extra={"chat_template_kwargs": {"enable_thinking": False, "x": 1}},
    )
    client.chat(_MESSAGES, extra={"chat_template_kwargs": {"x": 1}})
    assert sent[0][1]["chat_template_kwargs"] == {"enable_thinking": False, "x": 1}
    assert sent[1][1]["chat_template_kwargs"] == {"enable_thinking": True, "x": 1}


@pytest.mark.parametrize(
    "value,expected",
    [("1", True), ("true", True), ("ON", True), ("", False), ("0", False)],
)
def test_env_var(monkeypatch, value, expected):
    monkeypatch.setenv("MCS_ENABLE_THINKING", value)
    assert Config.from_env().enable_thinking is expected
