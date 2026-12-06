import io
import json
from email.message import Message
from urllib.error import HTTPError
from uuid import UUID

import pytest

from gpuranked_bench import client as transport
from gpuranked_bench.client import Client, Completion
from gpuranked_bench.prompts import prefill_prompt
from gpuranked_bench.runner import _batch_stats, _complete_median, _rate


class Response(io.BytesIO):
    status = 200

    def __init__(self, data=b"", content_type="text/event-stream"):
        super().__init__(data)
        self.headers = Message()
        self.headers["Content-Type"] = content_type


def stream(events):
    prefix = b": keepalive\n\n"
    body = b"".join(b"data: " + json.dumps(event).encode() + b"\r\n\r\n" for event in events)
    return Response(prefix + body + b"data: [DONE]\n\n")


def choice(content="", finish=None, **delta):
    return {"choices": [{"index": 0, "delta": {"content": content, **delta}, "finish_reason": finish}]}


def install_opener(monkeypatch, serve):
    requests = []

    class Opener:
        def open(self, request, timeout):
            payload = json.loads(request.data)
            requests.append(payload)
            return serve(payload)

    monkeypatch.setattr(transport, "build_opener", lambda *_: Opener())
    return requests


def test_sse_counts_real_tokens_and_salts_every_request(monkeypatch):
    def serve(_):
        return stream([
            choice(role="assistant"), choice(reasoning_content="thought"),
            choice("two words in a single chunk"), choice(finish="stop"),
            {"choices": [], "usage": {"prompt_tokens": 24, "completion_tokens": 12,
                                      "completion_tokens_details": {"reasoning_tokens": 2},
                                      "prompt_tokens_details": {"cached_tokens": 0}}},
        ])

    requests = install_opener(monkeypatch, serve)
    c = Client("http://localhost:8000/v1", "model")
    first, second = [c.complete("identical", 32) for _ in range(2)]
    assert not first.error and first.cache_n == 0
    assert first.output_events == 2 and first.completion_tokens == 12
    assert first.text == "two words in a single chunk" and first.saw_reasoning
    assert first.first_output <= first.last_output <= first.ended
    assert first.ttft_s >= 0 and first.nonce != second.nonce and UUID(first.nonce).version == 4
    for payload, result in zip(requests, (first, second)):
        assert payload["messages"] == [{"role": "user", "content": f"[run:{result.nonce}]\nidentical"}]
        assert payload["stream_options"]["include_usage"] is True
        assert payload["temperature"] == 0


@pytest.mark.parametrize("events,reason", [
    ([choice("ok", "stop"), {"timings": {"cache_n": 7}}, {"timings": {"cache_n": 0}}], "cached prompt"),
    ([choice("ok", "stop"), {"usage": {"prompt_tokens_details": {"cached_tokens": 1}}}], "cached prompt"),
    ([choice("ok", "stop"), {"usage": {"completion_tokens": True}}], "invalid completion_tokens"),
    ([choice("partial")], "finish_reason"),
    ([{"error": {"message": "worker stopped"}}], "worker stopped"),
])
def test_invalid_measurements_keep_failure(monkeypatch, events, reason):
    install_opener(monkeypatch, lambda _: stream(events))
    result = Client("http://localhost", "m").complete("p", 23)
    assert result.http_status == 200 and reason in result.error
    assert _batch_stats([result])["output_tokens"] is None


def test_unreported_usage_never_inferred_from_text_or_chunks(monkeypatch):
    install_opener(monkeypatch, lambda _: stream([choice("many words"), choice("some more", "stop")]))
    result = Client("http://localhost", "m").complete("p", 16)
    assert result.completion_tokens is None
    assert result.prompt_tokens is None and result.cache_n is None
    assert _batch_stats([result])["decode_tokens"] is None


def test_negotiates_stream_options_using_a_fresh_salt(monkeypatch):
    def serve(payload):
        if payload.get("stream_options"):
            raise HTTPError("http://localhost", 422, "unsupported", {}, io.BytesIO(b"unknown stream_options"))
        return stream([choice("done", "stop"), {"timings": {"cache_n": 0, "prompt_n": 8, "predicted_n": 2}}])

    requests = install_opener(monkeypatch, serve)
    c = Client("http://localhost", "m")
    result = c.complete("p", 2)
    c.complete("p", 2)
    assert result.option_retry["http_status"] == 422 and result.cache_n == 0 and result.completion_tokens == 2
    assert len({r["messages"][0]["content"] for r in requests}) == len(requests) == 3
    assert "stream_options" not in requests[-1]


def test_cached_auth_failure_never_reissues_request_or_leaks_key(monkeypatch):
    def forbidden(payload):
        raise HTTPError("http://localhost", 401, "unauthorized", {}, io.BytesIO(b"bad key: xyz123"))

    requests = install_opener(monkeypatch, forbidden)
    c = Client("http://localhost", "m", api_key="xyz123")
    first, second = [c.complete("p", 2) for _ in range(2)]
    assert first.http_status == second.http_status == 401 and len(requests) == 1
    assert "xyz123" not in first.error and "skipped" in second.error


def test_nonstream_reply_has_no_fake_ttft_or_decode(monkeypatch):
    obj = {"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
           "usage": {"completion_tokens": 2, "prompt_tokens": 8}}
    install_opener(monkeypatch, lambda _: Response(json.dumps(obj).encode(), "application/json"))
    result = Client("http://localhost", "m").complete("p", 23)
    stats = _batch_stats([result])
    assert result.ttft_s is None and result.text == "hello" and not result.error
    assert stats["output_tokens"] == 2 and stats["decode_tokens"] is None


def test_reported_first_event_tokens_are_used(monkeypatch):
    first = choice("A whole phrase")
    first["choices"][0]["logprobs"] = {"content": [{"token": word} for word in ("A", " whole", " phrase")]}
    events = [first, choice("!", "stop"), {"usage": {"completion_tokens": 4}}]
    install_opener(monkeypatch, lambda _: stream(events))
    result = Client("http://localhost", "m").complete("p", 12)
    assert result.first_event_tokens == 3 and _batch_stats([result])["decode_tokens"] == 1


def example(start, first, last, end, tokens):
    return Completion("uuid", start, "hash", ended=end, first_output=first, last_output=last,
                      output_events=2, text="result", finish_reason="stop", completion_tokens=tokens)


def test_aggregate_uses_common_span_and_measured_first_burst():
    a = example(0, 3, 5, 9, 7)
    a.first_event_tokens = 3
    b = example(1, 4, 7, 8, 9)
    stats = _batch_stats([a, b])
    assert stats["output_tokens"] == 16 and stats["wall_s"] == 9
    assert _rate([stats], "decode_tokens", "decode_s") == (7 - 3 + 9 - 1) / (7 - 3)
    a.reasoning_tokens = 2
    assert "not streamed" in _batch_stats([a, b])["decode_error"]


def test_single_chunk_and_incomplete_repetitions_suppress_decode():
    a = example(0, 3, 3, 4, 50)
    a.output_events = 1
    assert _batch_stats([a])["decode_tokens"] is None
    assert _complete_median([{"r": 1}, {"r": 100}, {"r": 3}], "r") == 3
    assert _complete_median([{"r": 1}, {"r": None}, {"r": 3}], "r") is None


def test_sizing_uses_actual_tokens_and_preserves_rejection(monkeypatch):
    c = Client("http://localhost", "m")

    def limited(prompt, max_tokens):
        count = len(prompt) // 3 + 20  # fake tokenizer with chat-template overhead
        result = example(0, 1, 2, 3, 1)
        result.prompt_tokens = count
        result.http_status = 200
        if count + max_tokens > 8192:
            result.error = "HTTP 413: context length exceeded"
            result.http_status = 413
            result.prompt_tokens = None
        return result

    monkeypatch.setattr(c, "complete", limited)
    supported = c.complete_sized(8192, prefill_prompt, 256)
    assert not supported.error and 0.98 * (8192 - 256) <= supported.prompt_tokens <= 8192 - 256
    rejected = c.complete_sized(32768, prefill_prompt, 1)
    assert rejected.http_status == 413 and rejected.prompt_tokens is None
    assert rejected.size_attempts[-1]["error"] == "HTTP 413: context length exceeded"


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/", "/v1/chat/completions"])
def test_base_url(suffix):
    assert Client("http://localhost" + suffix, "m").endpoint == "http://localhost/v1/chat/completions"


@pytest.mark.parametrize("url", ["ftp://localhost", "host", "http://user:pw@here", "http://here?key=secret"])
def test_invalid_urls(url):
    with pytest.raises(ValueError):
        Client(url, "m")
