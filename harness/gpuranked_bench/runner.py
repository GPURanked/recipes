"""The public natural-prompt benchmark.

A c=1 repetition runs the four domains serially; c=4 and c=8 schedule the same mix behind
a fresh barrier. Within a repetition, E2E divides total completion tokens by the sum of
batch wall times (first request start to last request completion). Decode divides tokens
after each stream's first emission by the sum of batch streaming spans (earliest first
emission to latest last emission). This measures delivered throughput including stalls.
With no first-event token count, the conventional TPOT estimate subtracts one token per
stream. The receipt distinguishes this estimate from an observed first-event count.
No rate uses the number of SSE chunks as a token count. Each published rate requires all
three complete repetitions. Cold prefill is input tokens / client TTFT at max_tokens=1.
"""

from concurrent.futures import ThreadPoolExecutor
from statistics import median
from threading import Barrier

from .client import Client, Completion
from .prompts import DECODE_PROMPTS, prefill_prompt


REPETITIONS = 3
OUTPUT_LIMIT = 256


def benchmark_protocol() -> dict:
    return {"name": "natural-v1", "repetitions": REPETITIONS, "temperature": 0,
            "decode_max_tokens": OUTPUT_LIMIT, "prefill_max_tokens": 1, "domains": list(DECODE_PROMPTS),
            "context_accepted_fraction": [0.98, 1.0], "first_event_tokens_if_unreported": 1}


def _batch(client: Client, names: list[str]) -> list[Completion]:
    if len(names) == 1:
        return [client.complete(DECODE_PROMPTS[names[0]], OUTPUT_LIMIT)]
    barrier = Barrier(len(names))

    def one(name: str) -> Completion:
        barrier.wait()
        return client.complete(DECODE_PROMPTS[name], OUTPUT_LIMIT)

    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        return list(pool.map(one, names))


def _batch_stats(results: list[Completion]) -> dict:
    """Retain the denominators and invalidity reasons so the aggregate can be audited."""
    start = min(r.started for r in results)
    end = max(r.ended for r in results)
    stats = {"start_s": start, "end_s": end, "wall_s": end - start, "output_tokens": None,
             "decode_s": None, "decode_tokens": None, "error": None, "decode_error": None}
    for r in results:
        if r.error or not r.completion_tokens or not (r.text or r.saw_reasoning):
            stats["error"] = r.error or "missing server-reported completion tokens or model output"
            return stats
    stats["output_tokens"] = sum(r.completion_tokens for r in results)
    tokens = 0
    for r in results:
        if r.output_events < 2 or r.last_output <= r.first_output:
            stats["decode_error"] = "no measurable first-to-last output interval"
            return stats
        if r.reasoning_tokens and not r.saw_reasoning:
            stats["decode_error"] = "reasoning tokens counted but not streamed"
            return stats
        after_first = r.completion_tokens - (r.first_event_tokens or 1)
        if after_first <= 0:
            stats["decode_error"] = "no measured tokens after the first output event"
            return stats
        tokens += after_first
    stats["decode_tokens"] = tokens
    stats["decode_s"] = max(r.last_output for r in results) - min(r.first_output for r in results)
    return stats


def _rate(batches: list[dict], tokens: str, seconds: str) -> float | None:
    if any(b[tokens] is None or not b[seconds] for b in batches):
        return None
    return sum(b[tokens] for b in batches) / sum(b[seconds] for b in batches)


def _complete_median(repetitions: list[dict], key: str) -> float | None:
    values = [r[key] for r in repetitions]
    if any(v is None for v in values):
        return None
    return median(values)


def run_benchmark(client: Client, *, include_128k: bool = False) -> dict:
    metrics = {}
    decode = {}
    windows = {}
    domains = list(DECODE_PROMPTS)
    for concurrency in (1, 4, 8):
        phase = f"c{concurrency}"
        windows[phase] = []
        repetitions = []
        groups = [[d] for d in domains] if concurrency == 1 else [domains * (concurrency // 4)]
        for _ in range(REPETITIONS):
            batches = []
            for group in groups:
                results = _batch(client, group)
                stats = _batch_stats(results)
                stats["requests"] = [dict(r.evidence(), domain=name) for r, name in zip(results, group)]
                windows[phase].append([stats["start_s"], stats["end_s"]])
                batches.append(stats)
            repetitions.append({
                "batches": batches,
                "decode_tok_s": _rate(batches, "decode_tokens", "decode_s"),
                "e2e_tok_s": _rate(batches, "output_tokens", "wall_s"),
            })
        prefix = phase if concurrency == 1 else phase + "_agg"
        for key in ("decode_tok_s", "e2e_tok_s"):
            metrics[f"{prefix}_{key}"] = _complete_median(repetitions, key)
        decode[phase] = repetitions

    prefill = {}
    for size in (8, 32, 128):
        runs = []
        if size != 128 or include_128k:
            for _ in range(REPETITIONS):
                r = client.complete_sized(size * 1024, prefill_prompt, 1)
                valid = not r.error and r.ttft_s and r.ttft_s > 0 and r.prompt_tokens
                record = r.evidence()
                if not valid and not r.error:
                    record["error"] = "cold prefill requires measured prompt tokens and a streamed TTFT"
                record["prefill_tok_s"] = r.prompt_tokens / r.ttft_s if valid else None
                record["ttft_ms"] = 1000 * r.ttft_s if valid else None
                runs.append(record)
        prefill[f"{size}k"] = {"requested": bool(runs), "target_tokens": size * 1024, "runs": runs}
        metrics[f"prefill_{size}k_tok_s"] = _complete_median(runs, "prefill_tok_s") if runs else None
        if size == 8:
            metrics["ttft_8k_ms"] = _complete_median(runs, "ttft_ms")
    return {
        "metrics": metrics, "decode": decode, "prefill": prefill, "windows": windows,
        "protocol": benchmark_protocol(),
    }
