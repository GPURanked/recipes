"""Translate a bench receipt into the repository's declarative recipe format."""

import json
from pathlib import Path
import re

METRIC_NAMES = {
    "c1DecodeTokS": "c1_decode_tok_s", "c1E2eTokS": "c1_e2e_tok_s",
    "c4AggDecodeTokS": "c4_agg_decode_tok_s", "c4AggE2eTokS": "c4_agg_e2e_tok_s",
    "c8AggDecodeTokS": "c8_agg_decode_tok_s", "c8AggE2eTokS": "c8_agg_e2e_tok_s",
    "ttft8kMs": "ttft_8k_ms", "prefill8kTokS": "prefill_8k_tok_s",
    "prefill32kTokS": "prefill_32k_tok_s", "prefill128kTokS": "prefill_128k_tok_s",
    "peakVramMib": "peak_vram_mib", "meanPowerW": "mean_power_w", "peakPowerW": "peak_power_w",
    "tokSPerWattC8": "c8_tok_s_per_watt", "tokSPerWattC1": "c1_tok_s_per_watt",
}

# An operator can describe the deployment. Measurements and verification belong to the harness.
METADATA = {"slug", "author", "authorGithub", "modelRepo", "modelFamily", "modelFile", "quant",
            "engine", "engineVersion", "launchCommand", "gpuClass", "gpuPriceKey", "mode",
            "weightSha256", "kvCache", "speculative", "maxContext", "runnerNode", "authorNote"}


def slugify(value):
    return re.sub("[^a-z0-9]+", "-", value.lower()).strip("-")


def load_metadata(path):
    if path is None:
        return {}
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("recipe metadata must be a JSON object")
    for key, value in obj.items():
        if key not in METADATA or not isinstance(value, str) or not value.strip():
            raise ValueError(f"unsupported or blank recipe metadata field {key!r}")
    if "slug" in obj and (obj["slug"] != slugify(obj["slug"]) or not obj["slug"]):
        raise ValueError("slug must contain lowercase ASCII letters, digits and internal hyphens")
    if obj.get("mode", "bare_metal") not in ("bare_metal", "confidential_compute"):
        raise ValueError("invalid recipe mode")
    # Mirror the repository's static launch/weight restrictions in the standalone exporter.
    # The repository validator remains authoritative when a submission is staged.
    weights = obj.get("modelFile", "") + "\n" + obj.get("launchCommand", "")
    if re.search(r"\.(?:bin|pt|pth|ckpt|pkl)\b", weights, re.I):
        raise ValueError("modelFile or launchCommand references a weight format banned by recipe validation")
    command_fields = obj.get("launchCommand", "") + "\n" + obj.get("engineVersion", "")
    prohibited = (
        r"--trust-remote-code", r"\bLD_(?:PRELOAD|LIBRARY_PATH)\s*=", r"\beval\s+",
        r"(?:curl|wget)\s+[^|\n]+\|\s*(?:sh|bash|zsh|python)",
    )
    if any(re.search(pattern, command_fields, re.I) for pattern in prohibited):
        raise ValueError("launchCommand or engineVersion violates repository recipe restrictions")
    return obj


def recipe_document(receipt: dict, out: Path):
    meta = receipt["recipe_metadata"]
    quality, hw = receipt["quality"], receipt["hardware"]
    devices = hw.get("devices", [])
    gpu_name = " + ".join(g["name"] for g in devices if g.get("name")) or hw.get("chip_model")
    capacities = [d.get("total_vram_mib") for d in devices]
    capacity_mib = sum(capacities) if capacities and all(capacities) else None
    if hw.get("unified_ram_bytes"):
        capacity_mib = hw["unified_ram_bytes"] / 1024**2
    price_key = gpu_name
    if len(devices) == 1 and gpu_name:
        price_key = re.sub(r"^(?:NVIDIA )?(?:GeForce )?", "", gpu_name)
    gpu_class = price_key
    if gpu_class and capacity_mib and len(devices) <= 1:
        capacity_label = f"{round(capacity_mib / 1024)}GB"
        if capacity_label.lower() not in gpu_class.replace(" ", "").lower():
            gpu_class += f" {capacity_label}"
    gpu_class = meta.get("gpuClass", gpu_class)
    model = meta.get("modelFamily", receipt["model"])
    engine = meta.get("engine")
    slug = meta.get("slug") or (slugify(f"{gpu_class or 'gpu'}-{model}-{engine or 'run'}")
                                + "-" + receipt["run_id"][:8])
    # Site hrefs are relative to public/. Respect a receipt already placed under public/receipts/.
    full = out.resolve()
    receipt_dir = next((p for p in full.parents if p.name == "receipts" and p.parent.name == "public"), None)
    href = ("/" + full.relative_to(receipt_dir.parent).as_posix() if receipt_dir
            else f"/receipts/{slug}/{out.name}")
    power_limit = devices[0].get("power_limit_w") if len(devices) == 1 else None
    metrics = {site: receipt["metrics"].get(key) for site, key in METRIC_NAMES.items()}
    label = f"{quality['tier']} · {quality['passed']}/{quality['total']}"
    doc = {
        "schemaVersion": "1.0", "id": slug, "slug": slug,
        "title": " · ".join(v for v in (model, engine, gpu_class) if v),
        "shortName": " ".join(v for v in (model, engine, meta.get("quant")) if v),
        "verifiedDate": receipt["finished_at"][:10], "verificationLevel": "community_receipt",
        "runnerNode": hw["hardware_probe"], "mode": meta.get("mode"),
        "gpuClass": gpu_class, "gpuPriceKey": meta.get("gpuPriceKey", price_key or gpu_class),
        "gpuSpec": gpu_name or gpu_class, "gpuVramTotalMib": capacity_mib, "powerLimitW": power_limit,
        "powerBadge": f"{power_limit:g} W cap" if power_limit else "Power cap unreported",
        "clocks": "See recorded offsets and samples in receipt", "driver": hw.get("driver_version"),
        "cuda": hw.get("cuda_version") or ("N/A (Apple Silicon)" if hw.get("chip_model") else "Unreported"),
        "modelFamily": model, "modelSlug": slugify(model) or slug,
        "modelRepo": None, "modelFile": None, "quant": None,
        "engine": engine, "author": None, "launchCommand": None,
        **meta, "qualityTier": quality["tier"], "qualityLabel": label,
        "qualitySummary": f"{quality['passed']} of {quality['total']} public gate cases passed.",
        "metrics": metrics, "keyFlags": {}, "engineeringNotes": [],
        "receipts": [{"label": out.name, "href": href, "kind": "json"}],
    }
    if quality["tier"] == "L2_CAVEAT":
        failed_ids = [row["id"] for row in quality["cases"] if not row["passed"]]
        doc["qualityCaveat"] = "Failed public cases: " + ", ".join(failed_ids)
    issues = [f"Supply {k}" for k in ("mode", "gpuClass", "author", "modelRepo", "modelFile",
                                        "quant", "engine", "launchCommand") if not doc[k]]
    for key in ("c1DecodeTokS", "c4AggDecodeTokS", "c8AggDecodeTokS", "prefill8kTokS",
                "peakVramMib", "meanPowerW", "tokSPerWattC8"):
        if not metrics[key] or metrics[key] <= 0:
            issues.append(f"Missing measurement for metrics.{key}")
    single_stream_card = (hw.get("chip_model") or
                          (metrics["c8AggDecodeTokS"] or 0) <= 1.15 * (metrics["c1DecodeTokS"] or 0))
    if single_stream_card and quality["tier"] == "L1_PROD" and not metrics["tokSPerWattC1"]:
        issues.append("Missing measurement for metrics.tokSPerWattC1")
    if quality["tier"] == "DQ":
        issues.append("Disqualified by the public quality gate")
    return doc, issues


def render_yaml(doc, issues):
    # JSON literals are valid YAML flow nodes. Quote arbitrary input, including server commands.
    def scalar(value):
        return json.dumps(value, ensure_ascii=True, allow_nan=False)

    lines = ["# Stage the raw receipt at " + scalar("public" + doc["receipts"][0]["href"])]
    lines.extend(f"# Draft: {issue}" for issue in issues)
    for k, value in doc.items():
        if k == "metrics":
            lines.append("metrics:")
            lines.extend(f"  {name}: {scalar(number)}" for name, number in value.items())
        else:
            lines.append(f"{k}: {scalar(value)}")
    return "\n".join(lines) + "\n"
