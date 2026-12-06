"""Exercise the normal CLI over real HTTP/SSE, including the repository's recipe shape."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

import pytest

from gpuranked_bench import cli
from gpuranked_bench.quality import CASES
from gpuranked_bench.recipe import load_metadata
from gpuranked_bench.telemetry import Telemetry


class MockServer(ThreadingHTTPServer):
    # Eight synchronized workers must be able to enter without TCP backlog delays.
    request_queue_size = 32
    daemon_threads = True


@pytest.fixture
def endpoint():
    recorded = []
    config = {"context_limit": 12000, "wrong_answers": False}
    answers = {case.id: case.expected for case in CASES}

    class Chat(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][0]["content"]
            recorded.append((prompt, body, self.path, self.headers.get("Authorization")))
            prompt_n = max(1, len(prompt) // 4)
            if prompt_n + body["max_tokens"] > config["context_limit"]:
                self.send_error(413, "fixture context is 12K")
                return
            match = re.search(r"Public gate v1 / ([-\w]+)\n", prompt)
            if match and body["max_tokens"] > 1:
                answer = "{}" if config["wrong_answers"] else json.dumps(answers[match[1]])
            else:
                answer = "Yes" if body["max_tokens"] == 1 else "The coastal village."
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def event(obj):
                self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
                self.wfile.flush()

            for fragment in ([answer] if body["max_tokens"] == 1 else [answer[:1], answer[1:]]):
                event({"choices": [{"index": 0, "delta": {"content": fragment}}]})
                time.sleep(0.002)
            event({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            event({"choices": [], "usage": {"prompt_tokens": prompt_n,
                   "completion_tokens": 1 if body["max_tokens"] == 1 else 8,
                   "prompt_tokens_details": {"cached_tokens": 0}}})
            self.wfile.write(b"data: [DONE]\n\n")

    with MockServer(("127.0.0.1", 0), Chat) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", recorded, config
        finally:
            server.shutdown()
            thread.join()


def test_receipt_through_http_and_recipe_export(endpoint, tmp_path, monkeypatch):
    # The transport and timing are real. Only the hardware sensor is a deterministic test double.
    class FixtureGPU(Telemetry):
        def __enter__(self):
            self.hardware = {"hardware_probe": "local_nvidia", "devices": [
                {"name": "Fixture GPU", "power_limit_w": 200, "total_vram_mib": 24576}]}
            return self

        def summary(self, c1_tok_s=None, c8_tok_s=None, windows=None):
            self.samples.extend({"monotonic_s": (a+b)/2, "power_w": 150.0, "vram_mib": 9600}
                                for ranges in windows.values() for a, b in ranges)
            return super().summary(c1_tok_s, c8_tok_s, windows)

    monkeypatch.setattr("gpuranked_bench.telemetry.Telemetry", FixtureGPU)
    url, requests, _ = endpoint
    out = tmp_path / "public" / "receipts" / "sample" / "r.json"
    yaml = tmp_path / "fixture.yaml"
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"slug": "fixture", "mode": "bare_metal", "author": "builder",
        "engine": "fixture", "quant": "FP8", "modelRepo": "fixture/model", "modelFile": "model.safetensors",
        "launchCommand": "fixture-server --model model.safetensors"}))
    monkeypatch.setenv("BENCH_TEST_TOKEN", "test-only")
    assert cli.main(["--url", url, "--model", "fixture", "--out", str(out), "--emit-yaml", str(yaml),
                     "--recipe-meta", str(meta), "--api-key-env", "BENCH_TEST_TOKEN", "--include-128k"]) == 0
    raw = out.read_text()
    data = json.loads(raw)
    assert "test-only" not in raw
    assert data["quality"]["total"] == 20 and data["quality"]["passed"] == 18
    assert data["quality"]["tier"] == "L2_CAVEAT"
    assert [r["http_status"] for r in data["quality"]["cases"][-2:]] == [413, 413]
    assert data["metrics"]["prefill_32k_tok_s"] is None and data["metrics"]["prefill_128k_tok_s"] is None
    assert data["metrics"]["ttft_8k_ms"] > 0
    for c, label in [(1, "decode"), (4, "agg_decode"), (8, "agg_decode")]:
        assert data["metrics"][f"c{c}_{label}_tok_s"] > 0
    assert data["metrics"]["c8_tok_s_per_watt"] == data["metrics"]["c8_agg_decode_tok_s"] / 150
    assert 'verificationLevel: "community_receipt"' in yaml.read_text()
    assert "/receipts/sample/r.json" in yaml.read_text()
    assert "# Draft:" not in yaml.read_text()
    salts = []
    for prompt, body, path, auth in requests:
        assert path == "/v1/chat/completions" and auth == "Bearer test-only"
        assert body["temperature"] == 0 and body["stream"] is True
        match = re.match(r"^\[run:([0-9a-f-]{36})\]\n", prompt)
        assert match
        salts.append(match[1])
    assert len(set(salts)) == len(requests)


def test_cli_disallows_colliding_paths_before_requests(tmp_path, capsys):
    path = str(tmp_path / "r")
    assert cli.main(["--model", "m", "--url", "https://example.invalid", "--out", path,
                     "--emit-yaml", path]) == 2
    assert "different paths" in capsys.readouterr().err and not Path(path).exists()


@pytest.mark.parametrize("obj", [{"metrics": {}}, {"verificationLevel": "lab_verified"},
                                 {"slug": "../outside"}, {"mode": "foo"},
                                 {"modelFile": "weight.pkl"}, {"launchCommand": "serve --trust-remote-code"}])
def test_metadata_cannot_override_measurements_or_identity(tmp_path, obj):
    f = tmp_path / "meta.json"
    f.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        load_metadata(f)


@pytest.mark.parametrize(("wrong_answers", "expected_exit", "tier"), [
    (False, 0, "L1_PROD"), (True, 1, "DQ"),
])
def test_module_cli_over_sse_without_hardware(endpoint, tmp_path, wrong_answers, expected_exit, tier):
    url, _, config = endpoint
    config.update(context_limit=131072, wrong_answers=wrong_answers)
    receipt = tmp_path / "receipt.json"
    result = subprocess.run(
        [sys.executable, "-m", "gpuranked_bench", "--url", url + "/v1", "--model", "fixture",
         "--out", str(receipt), "--remote"], cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == expected_exit, result.stderr
    data = json.loads(receipt.read_text())
    assert data["quality"]["tier"] == tier and data["quality"]["passed"] == (0 if wrong_answers else 20)
    assert data["hardware_probe"] == "remote_unverified" and data["metrics"]["peak_vram_mib"] is None
    assert data["metrics"]["prefill_32k_tok_s"] > 0 and data["metrics"]["prefill_128k_tok_s"] is None
    for phase in ("c1", "c4", "c8"):
        assert len(data["benchmark"]["decode"][phase]) == 3
    assert all(r["cache_n"] == 0 for r in data["quality"]["cases"])
