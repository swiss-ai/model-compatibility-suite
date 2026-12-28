"""Thin requests-based client for the OpenAI-compatible chat completions API.

Intentionally minimal: no automatic retries or response massaging, because the
raw wire behavior (SSE framing, tool_calls JSON, error bodies) is itself under
test. See SPEC.md section 5.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator

import requests

from . import recording
from .config import Config

# Module-level so the pace holds across ChatClient instances (e.g. successive
# per-model runs in a comparison), which all count against the same user quota.
_last_request_at = 0.0


def _throttle(rate_limit: float) -> None:
    """Sleep just long enough to keep outgoing requests under ``rate_limit``
    requests per MINUTE (the unit serving gateways express their caps in,
    e.g. 15 req/min). <= 0 disables throttling."""
    global _last_request_at
    if rate_limit <= 0:
        return
    wait = _last_request_at + 60.0 / rate_limit - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_request_at = time.monotonic()


def _record_iter_lines(resp: requests.Response) -> None:
    """Wrap ``resp.iter_lines`` so the streamed SSE body is recorded as the
    consumer drains it. Records on normal exhaustion or early close (finally),
    while the test context is still active. No-op when recording is off."""
    original = resp.iter_lines

    def teed(*args, **kwargs):
        buf = []
        try:
            for line in original(*args, **kwargs):
                if line:
                    buf.append(
                        line
                        if isinstance(line, str)
                        else line.decode("utf-8", "replace")
                    )
                yield line
        finally:
            recording.record("output", "\n".join(buf))

    resp.iter_lines = teed


def _detokenized_text(body: dict) -> str:
    """The text in a ``/detokenize`` response: vLLM names it ``prompt``, SGLang
    ``text``. A body with neither is a shape this client does not know, and says
    so rather than surfacing as a bare ``KeyError`` in every dependent check."""
    for key in ("prompt", "text"):
        if key in body:
            return body[key]
    raise ValueError(
        f"/detokenize response has neither 'prompt' nor 'text': {sorted(body)}"
    )


class ApiError(Exception):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body


class ChatClient:
    def __init__(self, config: Config):
        self.config = config

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.config.api_key:
            h["Authorization"] = f"Bearer {self.config.api_key}"
        return h

    def _payload(
        self,
        messages,
        *,
        stream,
        tools=None,
        tool_choice=None,
        max_tokens=None,
        stop=None,
        temperature=0.0,
        response_format=None,
        extra=None,
    ) -> dict:
        payload = {
            "model": self.config.model,
            "messages": messages,
            "stream": stream,
            "temperature": temperature,
        }
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stop is not None:
            payload["stop"] = stop
        if response_format is not None:
            payload["response_format"] = response_format
        if extra:
            payload.update(extra)
        return payload

    def _post(
        self, path: str, body: dict, *, stream: bool = False
    ) -> requests.Response:
        """POST ``body`` to ``path``, recording the request and (non-stream)
        response so every endpoint the suite touches -- /tokenize, /detokenize,
        /completions -- shows up under ``--record-responses``, not just
        /chat/completions."""
        recording.record("input", json.dumps(body, indent=2, ensure_ascii=False))
        _throttle(self.config.rate_limit)
        resp = requests.post(
            f"{self.config.api_base}{path}",
            headers=self._headers(),
            json=body,
            stream=stream,
            timeout=self.config.timeout,
        )
        if not stream:
            # Non-stream body is safe to read here; requests caches it so the
            # caller's .json()/.text still works.
            recording.record("output", resp.text)
        else:
            # Tee iter_lines so the SSE body is recorded as whoever consumes it
            # (client.stream() OR a test iterating raw() directly) drains it.
            _record_iter_lines(resp)
        return resp

    def _with_thinking(self, body: dict) -> dict:
        """``body`` with ``chat_template_kwargs.enable_thinking=true`` when the
        run asked for it (``--enable-thinking``), else ``body`` unchanged.

        A check that sets ``enable_thinking`` itself keeps its own value: those
        checks are about that kwarg, so the run-wide default must not flip them.
        Other ``chat_template_kwargs`` the check sends are kept."""
        if not self.config.enable_thinking:
            return body
        kwargs = body.get("chat_template_kwargs") or {}
        if not isinstance(kwargs, dict):
            return body
        return {**body, "chat_template_kwargs": {"enable_thinking": True, **kwargs}}

    def raw(self, payload: dict, *, stream: bool = False) -> requests.Response:
        """Escape hatch for error-path / malformed-request tests."""
        return self._post(
            "/chat/completions", self._with_thinking(payload), stream=stream
        )

    def chat(self, messages, **kw) -> dict:
        resp = self.raw(self._payload(messages, stream=False, **kw))
        if not resp.ok:
            raise ApiError(resp.status_code, resp.text)
        return resp.json()

    def stream(self, messages, **kw) -> Iterator[dict]:
        """Yield parsed SSE delta chunks until the [DONE] sentinel."""
        resp = self.raw(self._payload(messages, stream=True, **kw), stream=True)
        if not resp.ok:
            raise ApiError(resp.status_code, resp.text)
        for line in resp.iter_lines(decode_unicode=True):  # teed by raw() to record
            if not line or not line.startswith("data:"):
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                return
            yield json.loads(data)

    def complete(
        self, prompt: str, *, max_tokens: int, temperature: float = 0.0
    ) -> dict:
        """Generate from a raw ``/v1/completions`` prompt (no chat template applied).

        The path OpenWebUI and lm-eval hit: the CALLER renders the chat template and
        posts the resulting string. ``add_special_tokens`` is deliberately never sent,
        so the result reflects the server's own default -- what the BOS checks are
        meant to probe (same rationale as ``tokenize_chat``)."""
        body = {
            "model": self.config.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        resp = self._post("/completions", body)
        if not resp.ok:
            raise ApiError(resp.status_code, resp.text)
        return resp.json()

    @staticmethod
    def completion_text(response: dict) -> str:
        """The generated text from a ``/completions`` response."""
        return response["choices"][0].get("text") or ""

    def prompt_token_ids(self, prompt: str, n: int = 6) -> list:
        """Return the first ``n`` prompt token ids the server actually tokenized
        a raw ``/v1/completions`` prompt into, via ``prompt_logprobs`` (works
        through gateways that don't expose ``/tokenize``).

        The first ``prompt_logprobs`` entry is ``null`` (no logprob for the very
        first token), so position 0 is returned as ``None``; positions 1+ carry
        real ids.

        ``prompt_logprobs`` is a vLLM extension. Where the endpoint ignores it
        (SGLang), the ids come from the OpenAI-standard ``echo`` + ``logprobs``
        instead (see ``_echoed_prompt_token_ids``). Raises ApiError if neither
        gives the prompt tokens.

        ``add_special_tokens`` is deliberately never sent, so the result reflects
        the server's own default -- what the BOS checks are meant to probe (same
        rationale as ``tokenize_chat``)."""
        body = {
            "model": self.config.model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0,
            "prompt_logprobs": 0,
        }
        resp = self._post("/completions", body)
        if not resp.ok:
            raise ApiError(resp.status_code, resp.text)
        pl = resp.json()["choices"][0].get("prompt_logprobs")
        if not pl:
            return self._echoed_prompt_token_ids(prompt, n)
        return [int(next(iter(e))) if e else None for e in pl[:n]]

    def _echoed_prompt_token_ids(self, prompt: str, n: int) -> list:
        """``prompt_token_ids`` for an endpoint without ``prompt_logprobs``.

        ``echo`` + ``logprobs`` returns the prompt's tokens as strings, the
        leading BOS included. Each string is mapped back to its id with a
        no-specials ``/tokenize``; one that does not come back as a single token
        is reported as ``None``. Position 0 is ``None`` as on the
        ``prompt_logprobs`` path, so callers read both the same way."""
        body = {
            "model": self.config.model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0,
            "echo": True,
            "logprobs": 1,
        }
        resp = self._post("/completions", body)
        if not resp.ok:
            raise ApiError(resp.status_code, resp.text)
        logprobs = resp.json()["choices"][0].get("logprobs") or {}
        tokens = logprobs.get("tokens")
        if not tokens:
            raise ApiError(
                resp.status_code,
                "endpoint returned no prompt_logprobs and no echoed prompt tokens",
            )
        ids: list = [None]
        for token in tokens[1:n]:
            token_ids = self.tokenize(token, add_special_tokens=False)
            ids.append(token_ids[0] if len(token_ids) == 1 else None)
        return ids

    def tokenize(self, prompt: str, add_special_tokens: bool | None = None) -> list:
        """Token ids for ``prompt`` via the ``/tokenize`` endpoint.

        By default ``add_special_tokens`` is NOT sent, so the result reflects the
        server's own default -- the behavior every client that doesn't override
        the flag actually gets, and what the BOS checks are meant to probe (same
        rationale as ``tokenize_chat``). Pass True/False explicitly only where a
        test is about the flag itself (e.g. the no-specials round-trip checks)."""
        body = {"model": self.config.model, "prompt": prompt}
        if add_special_tokens is not None:
            body["add_special_tokens"] = add_special_tokens
        resp = self._post("/tokenize", body)
        if not resp.ok:
            raise ApiError(resp.status_code, resp.text)
        return resp.json()["tokens"]

    def tokenize_chat(
        self,
        messages: list,
        add_generation_prompt: bool = True,
        tools: list | None = None,
    ) -> list:
        """Token ids the server produces for ``messages`` via the ``/tokenize``
        endpoint's chat form -- the server applies its OWN chat template and then
        tokenizes the rendered string. This is the path a chat client hits, and the
        one the double-BOS bug lives on: the template emits the BOS, and if the
        server also tokenizes with ``add_special_tokens=True`` the prompt starts
        ``<s><s>...``. ``add_special_tokens`` is deliberately NOT sent, so the
        result reflects the server's own default for chat tokenization. ``tools``
        is passed through so templates that render the tool schema see it."""
        body = {
            "model": self.config.model,
            "messages": messages,
            "add_generation_prompt": add_generation_prompt,
        }
        if tools is not None:
            body["tools"] = tools
        # Same template branch as the chat requests, so the prompt /tokenize
        # renders is the one generation sees.
        resp = self._post("/tokenize", self._with_thinking(body))
        if not resp.ok:
            raise ApiError(resp.status_code, resp.text)
        return resp.json()["tokens"]

    def detokenize(self, tokens: list) -> str:
        """Text for ``tokens`` via the ``/detokenize`` endpoint, special tokens
        included.

        Two server differences are absorbed here so the suites see one behavior:

        * vLLM returns the text under ``prompt``, SGLang under ``text``.
        * SGLang drops special tokens unless ``skip_special_tokens`` is false
          (the BOS detokenizes to ``""``), while vLLM keeps them and ignores the
          field. Every caller reads special tokens off the result, so it is
          always sent as false.
        """
        resp = self._post(
            "/detokenize",
            {
                "model": self.config.model,
                "tokens": tokens,
                "skip_special_tokens": False,
            },
        )
        if not resp.ok:
            raise ApiError(resp.status_code, resp.text)
        return _detokenized_text(resp.json())

    # -- convenience helpers used by suites ---------------------------------

    @staticmethod
    def content(response: dict) -> str | None:
        return response["choices"][0]["message"].get("content")

    # Field names different stacks use for the separate reasoning channel:
    # vLLM/SGLang use `reasoning_content`; the swissai gateway uses `reasoning`
    # (the DeepSeek-style name). Accept either, in priority order.
    _REASONING_KEYS = ("reasoning_content", "reasoning")

    @staticmethod
    def reasoning_content(response: dict) -> str | None:
        """The separate reasoning channel a reasoning-parser populates, or None.

        Surfaced under different field names by different stacks (see
        `_REASONING_KEYS`). None means no reasoning channel was surfaced at all
        (a plain model, or a gateway that drops it)."""
        msg = response["choices"][0]["message"]
        return next((msg[k] for k in ChatClient._REASONING_KEYS if msg.get(k)), None)

    @staticmethod
    def reasoning_delta(delta: dict) -> str | None:
        """The reasoning piece from a streaming `delta`, under either field name."""
        return next(
            (delta[k] for k in ChatClient._REASONING_KEYS if delta.get(k)), None
        )

    @staticmethod
    def stream_text(chunks) -> str:
        out = []
        for ch in chunks:
            # The final chunk often carries usage with an empty `choices` list.
            for choice in ch.get("choices") or []:
                delta = choice.get("delta", {})
                if delta.get("content"):
                    out.append(delta["content"])
        return "".join(out)
