from copy import deepcopy
from decimal import Decimal
import json

import pytest

from gpuranked_bench.abba import METRICS, compare
from gpuranked_bench.cli import main
from gpuranked_bench.quality import CASES
from gpuranked_bench.runner import benchmark_protocol


def bracket(values=(10, 11, 12, 9)):
    return [
        {"schema_version": "gpuranked-bench/1", "run_id": str(i), "model": "m",
         "started_at": f"2026-01-01T00:0{i}:01Z", "finished_at": f"2026-01-01T00:0{i}:02Z",
         "metrics": dict.fromkeys(METRICS, value),
         "quality": {"version": "public-v1", "tier": "L1_PROD", "passed": 20, "total": 20,
                     "cases": [{"id": c.id, "passed": True} for c in CASES]},
         "protocol": benchmark_protocol(), "hardware": {"hardware_probe": "local_nvidia",
            "devices": [{"name": "test GPU", "power_limit_w": 200, "uuid_sha256": "a" * 64,
                         "graphics_clock_offset_mhz": 0, "memory_clock_offset_mhz": 0}]}}
        for i, value in enumerate(values)
    ]


def test_four_leg_means_and_exact_separation():
    result = compare(bracket())
    assert result["passed"]
    for row in result["metrics"].values():
        assert row["a_mean"] == 9.5 and row["b_mean"] == 11.5
        assert row["delta"] == 2 and row["delta_pct"] == pytest.approx(100 * 2 / 9.5)
        assert row["exact"]["delta_pct"] == "400/19"
    epsilon = Decimal("1.0000000000000000001")
    report = compare(bracket((1, epsilon, epsilon, 1)))
    assert report["passed"]
    for row in report["metrics"].values():
        assert row["exact"]["a_mean"] == "1" and row["exact"]["b_mean"] == str(epsilon)
        assert row["exact"]["legs"]["B2"] == str(epsilon)
        assert Decimal(row["exact"]["delta"]) == Decimal("1e-19")


def test_single_touching_metric_fails_even_with_positive_mean():
    legs = bracket()
    legs[1]["metrics"][METRICS[-1]] = 10
    result = compare(legs)
    assert result["metrics"][METRICS[-1]]["delta"] > 0
    assert not result["non_overlapping_legs"] and not result["passed"]
    assert not result["comparison_issues"] and not result["record_evidence_issues"]


@pytest.mark.parametrize("bad", [True, "4", 0, None, -2, float("nan"), float("inf"), Decimal("1e999999")])
def test_bad_measurement_is_never_a_zero_baseline(bad):
    legs = bracket()
    legs[0]["metrics"][METRICS[0]] = bad
    with pytest.raises(ValueError, match="A1"):
        compare(legs)


def test_paired_controls_and_evidence():
    legs = bracket()
    legs[1]["quality"]["tier"] = "DQ"
    legs[2]["protocol"]["repetitions"] = 1
    legs[2]["hardware"]["devices"][0]["power_limit_w"] += 50
    result = compare(legs)
    assert result["non_overlapping_legs"] and not result["passed"]
    assert len(result["comparison_issues"]) == 2
    assert any("L1_PROD" in i for i in result["record_evidence_issues"])
    assert any("protocol" in i for i in result["record_evidence_issues"])
    with pytest.raises(ValueError, match="distinct"):
        compare([legs[0], deepcopy(legs[0]), *legs[2:]])
    with pytest.raises(ValueError, match="order"):
        compare(list(reversed(legs)))


def test_comparison_preserves_intentional_change_but_rejects_drift_within_each_side():
    legs = bracket()
    for i, leg in enumerate(legs):
        engine = "baseline" if i in (0, 3) else "candidate"
        leg["model"] = f"{engine}-served-alias"
        leg["recipe_metadata"] = {"modelFamily": "qwen", "engineVersion": engine, "launchCommand": engine}
    assert compare(legs)["passed"]
    legs[2]["recipe_metadata"]["launchCommand"] = "different launch flags"
    result = compare(legs)
    assert not result["passed"] and len(result["comparison_issues"]) == 1
    assert "B1/B2" in result["comparison_issues"][0]
    assert "launchCommand" in result["comparison_issues"][0]


def test_profile_requires_matching_board_and_clock_settings():
    legs = bracket()
    legs[1]["hardware"]["devices"][0]["uuid_sha256"] = "b" * 64
    legs[2]["hardware"]["devices"][0]["graphics_clock_offset_mhz"] = 225
    result = compare(legs)
    assert result["non_overlapping_legs"] and not result["passed"]
    assert any("hardware" in issue for issue in result["comparison_issues"])
    assert any("non-stock" in issue for issue in result["record_evidence_issues"])


def test_quality_tier_alone_is_insufficient():
    legs = bracket()
    legs[0]["quality"]["cases"][1]["id"] = legs[0]["quality"]["cases"][0]["id"]
    legs[1]["quality"]["cases"][1]["passed"] = False
    legs[2]["quality"].pop("cases")
    result = compare(legs)
    assert not result["passed"] and len(result["record_evidence_issues"]) == 3
    assert result["non_overlapping_legs"]


def test_apple_compares_observable_controls():
    legs = bracket()
    for leg in legs:
        leg["hardware"] = {"hardware_probe": "local_apple", "chip_model": "Apple M5 Max",
                           "unified_ram_bytes": 128 * 2**30, "iogpu_wired_limit_mb": 96000}
    assert compare(legs)["passed"]
    legs[0]["hardware"]["iogpu_wired_limit_mb"] = 32768
    assert compare(legs)["comparison_issues"]


def test_uncaptured_controls_preserve_means_for_inspection():
    for probe in ("remote_unverified", "local_unavailable"):
        legs = bracket()
        for leg in legs:
            leg["hardware"] = {"hardware_probe": probe}
        result = compare(legs)
        assert result["non_overlapping_legs"] and not result["passed"]
        assert len(result["metrics"]) == 4 and not result["comparison_issues"]
        assert len(result["record_evidence_issues"]) == 4


def test_cli_exit_and_exact_decimals(tmp_path, capsys):
    args = ["abba"]
    paths = []
    for name, leg in zip(("a1", "b1", "b2", "a2"), bracket()):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(leg))
        paths.append(path)
        args.extend([f"--{name}", str(path)])
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["passed"]
    a1 = json.loads(paths[0].read_text())
    a1["hardware"] = {"hardware_probe": "remote_unverified"}
    paths[0].write_text(json.dumps(a1))
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["non_overlapping_legs"]
    a1["hardware"]["devices"] = [None]
    paths[0].write_text(json.dumps(a1))
    assert main(args) == 2
    assert "A1" in capsys.readouterr().err
