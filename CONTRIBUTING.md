# Contributing Recipes to GPURanked

Every recipe merged into `GPURanked/recipes` feeds directly into **[GPURanked.com](https://gpuranked.com)** World Records, `/gpu/[slug]` Silicon Hubs, `/models/[slug]` Model Hubs, and your static `/builders/[handle]` Trophy Case.

## 1. Run `gpuranked-bench`

Start your inference server (`vLLM`, `SGLang`, `llama.cpp`, `mlx-lm`, `Basalt`, `TensorRT-LLM`, etc.) with exact, reproducible flags, then run:

```bash
uvx --from "git+https://github.com/GPURanked/recipes#subdirectory=harness" \
  gpuranked-bench \
  --base-url http://127.0.0.1:8000/v1 \
  --model <org/model-name> \
  --gpu "<GPU Name + VRAM>" \
  --engine <Engine> \
  --quant <Quant> \
  --author <your-github-handle> \
  --out public/receipts/<slug>/receipt.json \
  --emit-yaml recipes/<gpu-folder>/<slug>.yaml
```

## 2. Quality Tiers (Be Honest!)

| Tier | Meaning |
|---|---|
| `L0_BIT_EXACT` | Bit-exact / lossless precision vs FP16/BF16 reference |
| `L1_PROD` | Passes quality gate cleanly for daily production coding/reasoning |
| `L2_CAVEAT` | Aggressive quantization or memory-cap trade-off; document caveats clearly in `qualitySummary` |

Missing measurements (e.g., if `128K` context was not tested) must be `null`, never `0`.

## 3. Hard Security Rules (Enforced by CI)

PRs will be rejected automatically if any recipe includes:
- `--trust-remote-code`
- Pickle weight extensions (`.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`)
- `LD_PRELOAD=`, `LD_LIBRARY_PATH=`, `eval`, or `curl|wget ... | sh/bash`
- Duplicate `slug` or missing receipt file under `public/receipts/`

## 4. Validate Locally & Open Your PR

```bash
npm ci
npm run validate
npm run test:security
```

Then push your branch and open a Pull Request to `main`.

- **Community Receipt (`community_receipt`)**: Eligible for merge as soon as CI passes and receipts match claimed metrics.
- **Lab-Verified (`lab_verified`)**: Assigned only after a maintainer reproduces the recipe on GPURanked lab silicon (`ok-to-bench`).
