## Recipe Submission Summary

- **GPU / Silicon**: <!-- e.g. RTX 5090 32GB, Apple M5 Max 128GB, H100 SXM 80GB -->
- **Model**: <!-- e.g. Qwen/Qwen4-35B-A3B -->
- **Engine & Quant**: <!-- e.g. vLLM 0.8.x · FP8 -->
- **Quality Tier**: <!-- L0_BIT_EXACT | L1_PROD | L2_CAVEAT -->
- **Verification Level**: `community_receipt` (maintainers promote to `lab_verified` after lab re-run)

## Verification Checklist

- [ ] Recipe YAML added under `recipes/<gpu>/<slug>.yaml`
- [ ] Raw telemetry JSON receipt attached under `public/receipts/...`
- [ ] `npm run validate` passes locally
- [ ] `npm run test:security` passes locally
- [ ] Zero `--trust-remote-code`, zero pickle weights (`.bin`/`.pt`/`.pth`/`.ckpt`/`.pkl`), zero env-injection flags
- [ ] Honest caveats documented in `qualitySummary` (no fabricated or zero-filled missing metrics)
