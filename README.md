# GPURanked Recipes & `gpuranked-bench`

Hardware-verified open-model inference recipes, raw telemetry receipts, and the open benchmark harness powering **[GPURanked.com](https://gpuranked.com)** — *Silicon World Records · By Model × By GPU*.

Every leaderboard entry on GPURanked.com is backed by a declarative YAML recipe in [`recipes/`](./recipes/), a raw JSON telemetry receipt in [`public/receipts/`](./public/receipts/), and an exact 1-command reproduction recipe.

---

## Run `gpuranked-bench` in 60 Seconds

Point `gpuranked-bench` at any OpenAI-compatible local or cloud inference endpoint (`vLLM`, `SGLang`, `llama.cpp`, `mlx-lm`, `Basalt`, `TensorRT-LLM`, `Ollama`):

```bash
uvx --from "git+https://github.com/GPURanked/recipes#subdirectory=harness" \
  gpuranked-bench \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen4-35B-A3B \
  --gpu "RTX 5090 32GB" \
  --engine vLLM \
  --quant FP8 \
  --author your-github-handle \
  --out public/receipts/my-run/receipt.json \
  --emit-yaml recipes/rtx5090/rtx5090-qwen4-35b-a3b-vllm-fp8.yaml
```

What `gpuranked-bench` captures automatically:
- **Throughput**: `c=1` single-stream decode (`tok/s`), `c=8` aggregate decode (`tok/s`), `8K` prefill (`tok/s`), plus optional `128K` prefill.
- **200 ms Hardware Telemetry**: peak VRAM (`MiB`), mean GPU power (`W`), and `tok/s per Watt` (`nvidia-smi` / Apple Silicon / ROCm).
- **20-Prompt Public Quality Gate**: verifiable coding, JSON schema, math, and tool-calling prompts — classifies runs honestly into `L0_BIT_EXACT`, `L1_PROD`, or `L2_CAVEAT`.
- **Cold ABBA Comparator**: interleaved paired runs (`A → B → B → A`) with cold KV-cache isolation to prevent thermal drift or prefix-cache cheating.

See [METHODOLOGY.md](./METHODOLOGY.md) for full measurement definitions and Roofline physics formulas.

---

## Submit a World Record or Community Receipt

1. Fork this repository and run `gpuranked-bench` against your endpoint (or use the interactive YAML generator at **[gpuranked.com/submit](https://gpuranked.com/submit)**).
2. Add your recipe YAML under `recipes/<gpu-slug>/<recipe-slug>.yaml` and your raw JSON receipt under `public/receipts/<run-dir>/<file>.json`.
3. Validate locally before opening your PR:
   ```bash
   npm ci
   npm run validate
   npm run test:security
   ```
4. Open a Pull Request against `main`. CI runs the static security & schema gate plus all 114 harness tests automatically.
   - Merged community submissions publish as **Community Receipt** (`community_receipt`).
   - Maintainers label top challengers `ok-to-bench` to re-run on owned lab silicon (`lab_verified`).

See [CONTRIBUTING.md](./CONTRIBUTING.md) for naming conventions and quality tier rules.

---

## Security Policy (Fail-Closed CI)

To keep every recipe 100% safe to copy-paste and verify:
- **Zero `--trust-remote-code`** anywhere in flags or commands.
- **Zero pickle weights** (`.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`) — binary-safe formats only (`.safetensors`, `.gguf`, `.basalt`, `.mlx`).
- **Zero `LD_PRELOAD` / `LD_LIBRARY_PATH`**, `eval`, or `curl | bash` pipe-to-shell patterns.
- Every local `/receipts/...` reference must exist on disk in `public/receipts/`.

---

## Repository Layout

```text
recipes/            Declarative YAML inference recipes grouped by GPU class
public/receipts/    Raw JSON benchmark telemetry & quality receipts
harness/            gpuranked-bench Python CLI (zero third-party runtime deps, 114 tests)
scripts/            Fail-closed recipe schema & security gate validator
METHODOLOGY.md      Benchmark rules, ABBA protocol, quality tiers, Roofline physics
CONTRIBUTING.md     Step-by-step PR submission guide
```
