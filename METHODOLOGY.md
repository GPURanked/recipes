# How GPURanked verifies inference results

A result identifies the model and weights, inference engine and flags, GPU configuration, benchmark version and quality score. The receipt is the unit of evidence. Attach it to every submission.

| Verification level | Who ran it | What the label establishes |
| --- | --- | --- |
| **COMMUNITY RECEIPT** · `community_receipt` | The contributor | A reproducible protocol, per-request measurements and a scored public gate. Hardware and deployment claims retain their recorded provenance. |
| **LAB-VERIFIED COLD ABBA** · `lab_verified` | GPURanked on its hardware | Maintainers reproduce the configuration. A challenge to an existing #1 requires four cold, power-matched legs, a passing quality gate and strict separation under the same protocol. |

The CLI exports community receipts. Only maintainers upgrade a recipe after a lab rerun. The verification level answers *who reproduced it*. The quality tier answers *what it got right*.

## Run the public harness

From a GPURanked checkout, start the inference server and supply the ID it serves. The harness requires Python 3.11+ and uses the standard library at runtime.

```sh
uvx --from ./harness gpuranked-bench --url http://127.0.0.1:8000 --model my-model --out receipt.json
```

For a persistent install in a Python environment, run `python -m pip install ./harness`. Both `gpuranked-bench --help` and `python -m gpuranked_bench --help` then work from any directory.

The CLI posts to the OpenAI-compatible chat completions endpoint. A server root, a `/v1` base and a full chat completions URL are accepted. For an authenticated endpoint, pass `--api-key-env NAME` with the name of your token environment variable. For a loopback SSH tunnel or reverse proxy to a different machine, pass `--remote`. Add `--include-128k` to measure 128K prefill.

## What a rate measures

Every inference request, including calibration and retries, starts its user message with a fresh `[run:<uuid>]`. This changes the first user tokens. A shared chat template can still contribute cached tokens. A positive reported `cache_n` or `cached_tokens` invalidates that request. A missing cache counter is recorded as `null`. Disable prefix caching for a cold challenge.

The speed suite uses the same four natural tasks at every load (prose, code, structured JSON and reasoning). Decoding uses temperature zero and an output cap of 256 tokens. At c=1 each repetition runs all four tasks serially. At c=4 each task runs once behind one barrier. At c=8 each task runs twice behind one barrier. Each metric needs three complete repetitions. The receipt reports their median and preserves every batch.

| Metric | Calculation |
| --- | --- |
| End-to-end output tok/s | Total reported completion tokens ÷ seconds from the earliest request start to the last completion. Includes prefill, queueing and stream completion. |
| Decode tok/s | Sum of completion tokens after each stream's first emission ÷ seconds from the earliest first output to the latest last output across the batch. |
| TTFT at 8K, ms | Milliseconds from request start to the first nonempty output event in the one-token prefill test. |
| Cold prefill tok/s | Actual input tokens, including the chat template, ÷ client TTFT in seconds. Includes transport, queueing and first-token work. |

For c=1 the harness sums the four token counts and corresponding durations before dividing. For concurrent decode, a stalled stream extends the batch interval. A text chunk can contain many tokens. The harness reads server counters. When the first emission carries its own token count, it subtracts that count. Otherwise it subtracts one per stream and records that assumption. Single-emission responses have no measurable decode interval. Buffered delivery can distort TTFT and decode. Streamed reasoning counts as output. Concealed reasoning with a reported token count makes decode timing unavailable.

Cold prefill requests use `max_tokens=1`. The target windows are 8,192, 32,768 and optionally 131,072 tokens. The harness reserves the output budget, calibrates against the server's prompt-token counts and accepts 98–100% of the remaining input budget. Calibration attempts are excluded from the median. Unsupported contexts retain the HTTP status and error in `benchmark.prefill` alongside a null rate. Missing token counts also produce null rates.

The historical RTX 5090 Basalt card reports **1,258.5 decode tok/s** using eight times median stream speed on its 8K workload. Its measured end-to-end result is **558.9 tok/s**. A public-v1 challenge remeasures both sides using the batch interval above. The card's $0.128 per million output tokens comes from the $0.58/hour snapshot at full decode utilization, or `0.58 × 1,000,000 / (3,600 × 1,258.5)`. Use the end-to-end rate for a serving-cost projection that includes prefill. [Record and raw receipts](../recipes/rtx5090/rtx5090-qwen4-35b-a3b-basalt-nvfp4-575w.yaml)

## Power and memory

- **Linux / NVIDIA.** A background sampler targets 200 ms intervals. Each row records the selected boards' used memory, board watts, temperature, SM clock, utilization and active throttle mask where exposed. Use `--gpu-ids 0,2` on a shared host. Default scope is all visible boards. Board power and memory are summed at each sample. Driver, driver-supported CUDA version, VRAM capacity, power limits and available clock settings or offsets accompany the samples. Unsupported clock offsets remain unknown.
- **Apple Silicon.** The receipt records chip name, unified RAM and the wired memory limit. The Apple GPU's in-use system memory supplies the peak GPU memory field. The local TCP listener's physical footprint is a separate reading and may exclude worker processes. GPU power is the `powermetrics` GPU estimate when accessible. Its scope differs from an NVIDIA board reading.
- **Remote.** A non-loopback endpoint, or an explicit `--remote`, gets `hardware_probe: remote_unverified`. Its client-side timing is still useful. To collect server power and memory, run the CLI on the inference host against its loopback address.

Overall mean and peak power and peak memory cover sampled benchmark time. The public quality gate runs separately. For c=1 and c=8, tok/s/W divides that load's median decode rate by mean watts from samples within its request windows. The receipt includes timestamps and sample counts. An empty window or unavailable sensor yields `null`.

## Public quality gate

All 20 public-v1 cases carry equal weight. Ten extraction cases require strict JSON with the requested facts, nested types and keys. The grader implements the Draft 2020-12 keywords used by the shipped schemas. Five cases ask for the results of Python or SQL logic. The harness grades returned values without executing generated code. Five retrievals place a tagged ledger entry at 10%, 50% and 90% depth in an 8K window and at 25% and 75% depth in a 32K window. The retrieval cases reserve 256 output tokens. [Public cases and grader](../harness/gpuranked_bench/quality.py) · [JSON Schema validation vocabulary](https://json-schema.org/draft/2020-12/json-schema-validation)

A case fails on truncation (`finish_reason=length`), missing normal stop, empty or fenced output, malformed JSON, duplicate keys, an invalid schema value, an incorrect answer or an invalid request. Unsupported contexts count against the full denominator. Replies, case IDs, stop reasons and available token counts stay in the receipt.

| Cases passed | Tier | Ranking treatment |
| --- | --- | --- |
| 19–20 / 20 (≥95%) | `L1_PROD` | Eligible for lab consideration |
| 17–18 / 20 (≥85%, <95%) | `L2_CAVEAT` | Publish with failed case IDs and a caveat |
| 0–16 / 20 (<85%) | `DQ` | Keep the diagnostic receipt. Exclude from rankings. |

`L0_BIT_EXACT` requires separate token-by-token parity against a declared oracle. A perfect public gate earns L1. Public cases can be memorized. Lab challenges may add a track-specific oracle or a committed holdout.

## Submit the recipe

Add `--emit-yaml recipe.yaml` for a scaffold in the site's recipe format. The HTTP inference API cannot identify the model file on disk or recover the launch command. Pass `--recipe-meta metadata.json` to fill those fields during the run. Replace the example values below with the settings used by your server.

```json
{
  "mode": "bare_metal",
  "author": "your-github-handle",
  "engine": "vLLM",
  "engineVersion": "your-pinned-revision",
  "modelFamily": "your-model-family",
  "modelRepo": "your-org/your-model",
  "modelFile": "model.safetensors",
  "quant": "BF16",
  "launchCommand": "vllm serve your-org/your-model --revision your-weight-revision --served-model-name my-model"
}
```

Use `gpuClass`, `gpuPriceKey` and `slug` when needed to match an existing leaderboard cell or price row. Include deployment details such as `weightSha256`, `kvCache`, `speculative` and `maxContext` where known. Metadata cannot set the verification level, quality score or measured rates. Supply a launch command suitable for publication.

Place the YAML under `recipes/<gpu>/<slug>.yaml`. Place its JSON receipt at the `public/receipts/...` path printed by the CLI. Run `npm run validate` and `npm run test:security`, then open the PR. The site requires positive power, memory, efficiency and primary throughput values. Missing required measurements or metadata leave a marked draft. A DQ export retains its DQ tier and is ineligible for staging. [Submission rules](../CONTRIBUTING.md) · [Current recipe checks](../scripts/validate-recipes.mjs)

## Challenge an existing #1

1. Identify the incumbent A and challenger B. Pin each configuration's weights, tokenizer, engine revision, launch flags and context settings. Use the same host, devices, power limits, stock clocks, input mix, request budgets and quality gate. Disclose the intended difference.
2. Restart the server and clear its request/KV cache before **each** leg, including the second B leg. Use the same server-readiness procedure each time. Save four independent receipts in **A1 → B1 → B2 → A2** order. The CLI targets a running server. The operator controls restart and device state.
3. Run the comparator from the checkout.

   ```sh
   uvx --from ./harness gpuranked-bench abba --a1 a1.json --b1 b1.json --b2 b2.json --a2 a2.json
   ```

For c=1, c=4 and c=8 decode and 8K prefill, compute `A = (A1 + A2) / 2`, `B = (B1 + B2) / 2`, absolute delta `B − A` and percentage delta `100 × (B − A) / A`. Each of the four metrics must satisfy **min(B1, B2) > max(A1, A2)**. A tie fails. The report keeps ordinary numeric summaries alongside exact values in each metric's `exact` object. A recurring decimal is written as a fraction. `non_overlapping_legs` describes the numeric result. Read `comparison_issues` for mismatched inputs and `record_evidence_issues` for an unverified host, unavailable hardware controls or inadequate quality evidence. A remote run can show separation and still fail the record check.

GPURanked checks the restart history, platform-specific controls and raw evidence on its hardware before awarding the record.

The benchmark command exits 0 for a passing run, 1 for DQ, unavailable primary measurements or an incomplete requested YAML, and 2 for invalid inputs or I/O errors. A supported 8K run can still succeed with null 32K or 128K rates. The comparator exits 0 for a passing comparison, 1 for overlap or insufficient evidence, and 2 for invalid inputs.

## Non-pay-to-win sponsor firewall

Sponsors may contribute compute, hardware or prize money. Sponsorship buys no ranking position, scoring change, gate waiver or choice of which legs get published. The same protocol and rerun rules apply to a sponsor's engine, a lab-maintained engine and an independent submission.

## Conflict-of-interest disclosure

In the PR, name the people or organizations that supplied the GPU, compute credits, prize or patch. Disclose employment, ownership, consulting and maintainer relationships with the engine, hardware vendor or cloud being measured. State who ran the test and who reviewed it. An interested contributor can submit and explain a result. An independent maintainer reviews the evidence before lab promotion. Publish corrections with the replacement receipt and the reason for the change.
