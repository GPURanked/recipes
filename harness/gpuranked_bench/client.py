"""Minimal OpenAI chat transport. Every HTTP inference request receives a fresh UUIDv4."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from hashlib import sha256
from http.client import HTTPException
import json
import math
import time
from typing import Any, BinaryIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

@dataclass
class Completion:
    nonce: str
    started: float
    prompt_sha256: str
    ended: float = 0
    first_output: float | None = None
    last_output: float | None = None
    output_events: int = 0
    first_event_tokens: int | None = None
    saw_reasoning: bool = False
    reasoning_tokens: int = 0
    text: str = ""
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cache_n: int | None = None
    http_status: int | None = None
    error: str | None = None
    size_attempts: list[dict] = field(default_factory=list)
    option_retry: dict | None = None

    @property
    def ttft_s(self) -> float | None:
        if self.first_output is None:
            return None
        return self.first_output - self.started

    def evidence(self) -> dict:
        """Keep sufficient timings to recompute batch overlap, plus the actual counters."""
        return {
            "nonce": self.nonce, "prompt_sha256": self.prompt_sha256,
            "http_status": self.http_status, "error": self.error, "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "cache_n": self.cache_n, "start_s": self.started, "first_output_s": self.first_output,
            "last_output_s": self.last_output, "end_s": self.ended, "ttft_s": self.ttft_s,
            "output_events": self.output_events, "first_event_tokens": self.first_event_tokens,
            "reasoning_streamed": self.saw_reasoning, "reasoning_tokens": self.reasoning_tokens,
            "output_sha256": sha256(self.text.encode()).hexdigest(), "option_retry": self.option_retry,
            "size_attempts": self.size_attempts,
        }


def _counter(value: Any, name: str) -> int:
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError(f"invalid {name} counter: {value!r}")
    return value


def _consume_event(event: dict, result: Completion, streamed: bool) -> None:
    if not isinstance(event, dict):
        raise ValueError("invalid response object")
    if "error" in event:
        raise ValueError(f"server error: {str(event['error'])[:1500]}")
    usage = event.get("usage") or {}
    timings = event.get("timings") or {}
    for field_name, timing_name in (("prompt_tokens", "prompt_n"), ("completion_tokens", "predicted_n")):
        value = usage.get(field_name, timings.get(timing_name))
        if value is not None:
            setattr(result, field_name, _counter(value, field_name))

    prompt_details = usage.get("prompt_tokens_details") or {}
    for source in (event, timings, usage, prompt_details):
        for key in ("cache_n", "cached_tokens"):
            if key in source and source[key] is not None:
                result.cache_n = max(result.cache_n or 0, _counter(source[key], key))
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if reasoning is not None:
        result.reasoning_tokens = _counter(reasoning, "reasoning_tokens")

    for choice in event.get("choices") or []:
        if choice.get("index", 0) != 0:
            raise ValueError("unexpected extra completion choice")
        delta = choice.get("delta" if streamed else "message") or {}
        content = delta.get("content") or ""
        thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
        if not isinstance(content, str) or not isinstance(thought, str):
            raise ValueError("invalid text delta")
        content.encode("utf-8")  # Reject unpaired surrogates before hashing or exporting text.
        result.text += content
        if thought:
            result.saw_reasoning = True
        if streamed and (content or thought):
            now = time.monotonic()
            if result.first_output is None:
                result.first_output = now
                # Cumulative usage attached to the first output event counts the whole burst.
                count = usage.get("completion_tokens")
                if count:
                    result.first_event_tokens = _counter(count, "completion_tokens")
                elif not thought:
                    logprobs = (choice.get("logprobs") or {}).get("content")
                    if isinstance(logprobs, list) and logprobs:
                        result.first_event_tokens = len(logprobs)
            result.last_output = now
            result.output_events += 1
        if choice.get("finish_reason") is not None:
            result.finish_reason = choice["finish_reason"]


def _events(stream: BinaryIO) -> Iterator[str]:
    """SSE records end at a blank line. Ignore comments and join multiline data fields."""
    lines = []
    for raw in stream:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line and lines:
            yield "\n".join(lines)
            lines = []
        elif line.startswith("data:"):
            lines.append(line[5:].removeprefix(" "))
    if lines:
        yield "\n".join(lines)


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # A benchmark targets one declared endpoint and may carry a bearer credential.
        return None


class Client:
    def __init__(self, url: str, model: str, *, api_key: str | None = None, timeout: float = 300):
        base = url.rstrip("/")
        parsed = urlsplit(base)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("--url must be an absolute HTTP(S) URL")
        if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
            raise ValueError("--url may not contain credentials, a query string or a fragment")
        parsed.port  # Validate port before starting the suite.
        if not model.strip() or not (timeout > 0 and math.isfinite(timeout)):
            raise ValueError("model must be nonempty and timeout must be finite and positive")
        if base.endswith("/chat/completions"):
            self.endpoint = base
        elif base.endswith("/v1"):
            self.endpoint = base + "/chat/completions"
        else:
            self.endpoint = base + "/v1/chat/completions"
        self.model = model
        self.timeout = timeout
        self._key = api_key
        self._include_usage = True
        self._auth_failure: tuple[int, str] | None = None
        self._chars_per_token: dict[Callable, float] = {}

    def _request(self, prompt: str, max_tokens: int, include_usage: bool) -> Completion:
        nonce = str(uuid4())
        content = f"[run:{nonce}]\n{prompt}"
        result = Completion(nonce=nonce, started=time.monotonic(), prompt_sha256=sha256(content.encode()).hexdigest())
        if self._auth_failure:
            result.http_status, detail = self._auth_failure
            result.error = f"skipped after earlier HTTP {result.http_status}: {detail}"
            result.ended = result.started
            return result
        payload = {"model": self.model, "max_tokens": max_tokens, "temperature": 0, "stream": True,
                   "messages": [{"role": "user", "content": content}]}
        if include_usage:
            payload["stream_options"] = {"include_usage": True}
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
        if self._key:
            headers["Authorization"] = "Bearer " + self._key
        request = Request(self.endpoint, data=json.dumps(payload).encode(), headers=headers)
        opener = build_opener(_NoRedirect)
        result.started = time.monotonic()
        try:
            with opener.open(request, timeout=self.timeout) as response:
                result.http_status = response.status
                if response.headers.get_content_type() == "application/json":
                    _consume_event(json.load(response), result, streamed=False)
                else:
                    for data in _events(response):
                        if data.strip() == "[DONE]":
                            break
                        _consume_event(json.loads(data), result, streamed=True)
            if result.cache_n:
                result.error = f"cached prompt tokens reported: {result.cache_n}"
            elif result.finish_reason not in ("length", "stop"):
                result.error = f"missing or unsupported finish_reason: {result.finish_reason!r}"
            elif result.completion_tokens is not None and result.completion_tokens > max_tokens:
                result.error = "completion token count exceeds requested max_tokens"
        except HTTPError as exc:
            result.http_status = exc.code
            try:
                detail = exc.read(2048).decode("utf-8", "replace")
            except (OSError, HTTPException) as io_error:
                detail = str(io_error)
            finally:
                exc.close()
            if self._key:
                detail = detail.replace(self._key, "[redacted]")
            result.error = f"HTTP {exc.code}: {detail}"
            if exc.code in (401, 403):
                self._auth_failure = (exc.code, detail)
        except (ValueError, AttributeError, TypeError, RecursionError, OSError, URLError, HTTPException) as exc:
            result.error = f"{type(exc).__name__}: {exc}"
        result.ended = time.monotonic()
        return result

    def complete(self, prompt: str, max_tokens: int) -> Completion:
        """Request include_usage when supported. Never substitute SSE-event or word counts."""
        result = self._request(prompt, max_tokens, self._include_usage)
        if self._include_usage and result.http_status in (400, 422):
            message = (result.error or "").lower()
            if "stream_options" in message or "include_usage" in message:
                self._include_usage = False
                retry = self._request(prompt, max_tokens, False)
                retry.option_retry = {"http_status": result.http_status, "error": result.error, "nonce": result.nonce}
                return retry
        return result

    def complete_sized(self, target_tokens: int, render: Callable[[int], str], max_tokens: int) -> Completion:
        """Use the endpoint's own counts, including its chat template and the fresh salt.

        Reserve the requested output budget and aim for 99% of the remaining context.
        Accept only [98%, 100%] of that input budget, allowing tokenizer and nonce
        variation without silently measuring an undersized or an over-limit context. Calibration
        probes and discarded out-of-range attempts do not contribute performance measurements.
        """
        attempts = []

        def record(result: Completion, chars: int) -> None:
            attempts.append({"filler_chars": chars, "prompt_tokens": result.prompt_tokens,
                             "http_status": result.http_status, "nonce": result.nonce, "error": result.error})

        # Shared renderers can have different token densities (prose versus a station ledger).
        # Bound instances can be unhashable; the method function identifies the corpus family.
        family = getattr(render, "__func__", render)
        overhead = len(render(0))
        if family not in self._chars_per_token:
            chars = 4096
            probe = self.complete(render(chars), 1)
            record(probe, chars)
            if probe.error or not probe.prompt_tokens:
                probe.error = probe.error or "context calibration requires server-reported prompt tokens"
                probe.size_attempts = attempts
                return probe
            self._chars_per_token[family] = (chars + overhead) / probe.prompt_tokens
        input_budget = target_tokens - max_tokens
        aim = input_budget * 0.99
        backoff = False
        density = self._chars_per_token[family]
        for _ in range(4):
            chars = max(1, min(16 * target_tokens, int(aim * density) - overhead))
            response = self.complete(render(chars), max_tokens)
            record(response, chars)
            if (not backoff and response.http_status in (400, 413, 422)
                    and "context" in (response.error or "").lower()):
                # Distinguish an overestimated first candidate from an unsupported window.
                # All rejected attempts and their actual status codes remain in the receipt.
                density *= 0.90
                backoff = True
                continue
            if response.error or not response.prompt_tokens:
                response.error = response.error or "context size requires server-reported prompt tokens"
                break
            density = (chars + overhead) / response.prompt_tokens
            if 0.98 * input_budget <= response.prompt_tokens <= input_budget:
                self._chars_per_token[family] = density
                break
        else:
            response.error = response.error or (
                f"context out of tolerance: measured {response.prompt_tokens}, input budget {input_budget}"
            )
        response.size_attempts = attempts
        return response
