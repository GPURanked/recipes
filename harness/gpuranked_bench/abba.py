"""Audit a chronological A1/B1/B2/A2 bracket of bench-v1 receipts."""

from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal, Inexact, localcontext
from fractions import Fraction
import math
import re

from .quality import CASES
from .runner import benchmark_protocol


METRICS = ("c1_decode_tok_s", "c4_agg_decode_tok_s", "c8_agg_decode_tok_s", "prefill_8k_tok_s")
LEGS = ("A1", "B1", "B2", "A2")
PAIR_CONTROLS = (
    "engine", "engineVersion", "modelFamily", "modelRepo", "modelFile", "weightSha256",
    "quant", "launchCommand", "kvCache", "speculative", "maxContext", "mode",
)
_CASE_IDS = {case.id for case in CASES}


def _rate(value, leg, metric) -> Fraction:
    if type(value) not in (int, float, Decimal):
        raise ValueError(f"{leg}: missing or nonnumeric {metric}")
    number = Decimal(str(value))
    if not number.is_finite() or number <= 0 or not 0 < float(number) < math.inf:
        raise ValueError(f"{leg}: {metric} must be a finite positive receipt metric")
    return Fraction(number)


def _exact(value: Fraction) -> str:
    """Emit an exact decimal when possible, otherwise an exact reduced fraction."""
    with localcontext() as context:
        # Enough digits for the exact decimal expansion of any terminating p/q.
        context.prec = value.numerator.bit_length() + value.denominator.bit_length() + 2
        context.traps[Inexact] = True
        try:
            return str(Decimal(value.numerator) / Decimal(value.denominator))
        except Inexact:
            return str(value)


def _approx(value: Fraction) -> float | None:
    # A percent change may exceed binary64 even when both original rates fit.
    try:
        return float(value)
    except OverflowError:
        return None


def _metric(receipts, name) -> dict:
    rates = {leg: _rate(r["metrics"].get(name), leg, name) for leg, r in zip(LEGS, receipts)}
    a = (rates["A1"] + rates["A2"]) / 2
    b = (rates["B1"] + rates["B2"]) / 2
    delta = b - a
    summary = {"a_mean": a, "b_mean": b, "delta": delta, "delta_pct": 100 * delta / a}
    return {
        "legs": {leg: float(rate) for leg, rate in rates.items()},
        **{key: _approx(value) for key, value in summary.items()},
        "exact": {
            "legs": {leg: _exact(rate) for leg, rate in rates.items()},
            **{key: _exact(value) for key, value in summary.items()},
        },
        "non_overlapping_legs": min(rates["B1"], rates["B2"]) > max(rates["A1"], rates["A2"]),
    }


def _validate_shape(receipt, leg):
    if not isinstance(receipt, dict) or receipt.get("schema_version") != "gpuranked-bench/1":
        raise ValueError(f"{leg}: expected a gpuranked-bench/1 receipt")
    for key in ("metrics", "quality", "hardware", "protocol"):
        if not isinstance(receipt.get(key), dict):
            raise ValueError(f"{leg}: missing or invalid {key}")
    if not isinstance(receipt.get("model"), str) or not receipt["model"].strip():
        raise ValueError(f"{leg}: missing served model identifier")
    metadata = receipt.get("recipe_metadata", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise ValueError(f"{leg}: invalid recipe_metadata")
    devices = receipt["hardware"].get("devices", [])
    if not isinstance(devices, list) or any(not isinstance(d, dict) for d in devices):
        raise ValueError(f"{leg}: invalid hardware devices")
    try:
        start = datetime.fromisoformat(receipt["started_at"])
        end = datetime.fromisoformat(receipt["finished_at"])
        if not start.tzinfo or not end.tzinfo or end <= start:
            raise ValueError
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{leg}: invalid run interval with timezone") from None
    return start, end


def _l1_quality(quality: dict) -> bool:
    rows = quality.get("cases")
    if not isinstance(rows, list) or len(rows) != len(_CASE_IDS):
        return False
    if any(not isinstance(r, dict) or not isinstance(r.get("id"), str)
           or type(r.get("passed")) is not bool for r in rows):
        return False
    passed = sum(r["passed"] for r in rows)
    if "pass_rate" in quality and not _json_equal(quality["pass_rate"], passed / len(rows)):
        return False
    return (
        {r["id"] for r in rows} == _CASE_IDS
        and quality.get("version") == "public-v1"
        and quality.get("total") == len(rows) and quality.get("passed") == passed
        and passed >= 19 and quality.get("tier") == "L1_PROD"
    )


def _json_equal(a, b) -> bool:
    # The CLI reads decimal counters exactly. The in-process runner uses Python floats.
    if type(a) in (int, float, Decimal) and type(b) in (int, float, Decimal):
        return Decimal(str(a)) == Decimal(str(b))
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _hardware_controls(hw, leg, evidence):
    probe = hw.get("hardware_probe")
    if probe == "local_apple":
        chip, ram = hw.get("chip_model"), hw.get("unified_ram_bytes")
        if not isinstance(chip, str) or not chip.strip() or type(ram) is not int or ram <= 0:
            evidence.append(f"{leg}: Apple chip or unified RAM unreported")
        return probe, chip, ram, hw.get("iogpu_wired_limit_mb")
    if probe != "local_nvidia":
        evidence.append(f"{leg}: no local server hardware evidence ({probe or 'unknown'})")
        return (probe,)

    devices = sorted(hw.get("devices", []), key=lambda d: (str(d.get("uuid_sha256")), str(d.get("index"))))
    if not devices:
        evidence.append(f"{leg}: no NVIDIA board identified")
    profile = []
    for gpu in devices:
        name = gpu.get("name") or "GPU"
        identity = gpu.get("uuid_sha256")
        cap = gpu.get("power_limit_w")
        if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
            evidence.append(f"{leg}: {name} board identity unreported")
        if type(cap) not in (int, float, Decimal) or not Decimal(str(cap)).is_finite() or cap <= 0:
            evidence.append(f"{leg}: {name} power limit unverified")
        offsets = (gpu.get("graphics_clock_offset_mhz"), gpu.get("memory_clock_offset_mhz"))
        applied = (gpu.get("application_graphics_clock_mhz"), gpu.get("application_memory_clock_mhz"))
        default = (gpu.get("default_graphics_clock_mhz"), gpu.get("default_memory_clock_mhz"))
        if any(value is not None and value != 0 for value in offsets):
            evidence.append(f"{leg}: {name} reports non-stock clock offset")
        elif None in offsets:
            evidence.append(f"{leg}: {name} stock clock offsets unverified")
        if any(a is not None and d is not None and a != d for a, d in zip(applied, default)):
            evidence.append(f"{leg}: {name} application clocks differ from defaults")
        profile.append((name, identity, gpu.get("total_vram_mib"), cap, offsets, applied, default))
    return probe, profile


def compare(receipts: Sequence[dict]) -> dict:
    if len(receipts) != 4:
        raise ValueError("supply four receipts in A1, B1, B2, A2 order")
    intervals = [_validate_shape(receipt, leg) for leg, receipt in zip(LEGS, receipts)]
    ids = [r.get("run_id") for r in receipts]
    if not all(isinstance(i, str) and i.strip() for i in ids) or len(set(ids)) != 4:
        raise ValueError("four distinct run IDs are required")
    if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
        raise ValueError("run timestamps do not follow A1, B1, B2, A2 order")

    issues = []
    evidence = []
    protocols = [r["protocol"] for r in receipts]
    if any(not _json_equal(p, protocols[0]) for p in protocols):
        issues.append("benchmark protocols differ")
    if any(not _json_equal(p, benchmark_protocol()) for p in protocols):
        evidence.append("a leg does not declare the public benchmark protocol")

    metadata = [r.get("recipe_metadata", {}) for r in receipts]
    families = {m["modelFamily"] for m in metadata if m.get("modelFamily")}
    if len(families) > 1:
        issues.append("model families differ")
    elif len({r["model"] for r in receipts}) > 1 and not all(m.get("modelFamily") for m in metadata):
        issues.append("served model identifiers differ without a common modelFamily")

    # Each side can deliberately change engine, quant or launch flags versus its opponent.
    # Contradictory deployment evidence within a repeated side invalidates the bracket.
    for i, j in ((0, 3), (1, 2)):
        changed = [k for k in PAIR_CONTROLS if k in metadata[i] and k in metadata[j]
                   and metadata[i][k] != metadata[j][k]]
        if receipts[i]["model"] != receipts[j]["model"]:
            changed.append("served model")
        for key in ("driver_version", "cuda_version"):
            left, right = receipts[i]["hardware"].get(key), receipts[j]["hardware"].get(key)
            if left is not None and right is not None and left != right:
                changed.append(key)
        if changed:
            issues.append(f"{LEGS[i]}/{LEGS[j]} deployment controls differ: {', '.join(changed)}")

    profiles = []
    for leg, receipt in zip(LEGS, receipts):
        if not _l1_quality(receipt["quality"]):
            evidence.append(f"{leg}: requires a consistent L1_PROD result on all 20 public cases")
        profiles.append(_hardware_controls(receipt["hardware"], leg, evidence))
    if any(p != profiles[0] for p in profiles):
        issues.append("reported hardware, power limit or clock controls differ")

    metrics = {name: _metric(receipts, name) for name in METRICS}
    separated = all(row["non_overlapping_legs"] for row in metrics.values())
    return {
        "run_ids": dict(zip(LEGS, ids)), "metrics": metrics, "non_overlapping_legs": separated,
        "comparison_issues": issues, "record_evidence_issues": evidence,
        "passed": separated and not issues and not evidence,
    }
