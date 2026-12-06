import json
import re
from collections import Counter
from types import SimpleNamespace

import pytest

from gpuranked_bench.quality import CASES, grade, run_quality, validate_json_schema_manual


by_id = {case.id: case for case in CASES}


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
def test_published_expected_answers_pass(case):
    assert grade(case, json.dumps(case.expected, sort_keys=True), "stop") == (True, "ok")


def test_gate_composition_and_needle_placement():
    assert len(by_id) == 20
    assert Counter(c.category for c in CASES) == {"extraction": 10, "logic": 5, "retrieval": 5}
    needles = [c for c in CASES if c.category == "retrieval"]
    assert Counter(c.target_tokens for c in needles) == {8192: 3, 32768: 2}
    for case in needles:
        prompt = case.render(case.target_tokens * 4)
        assert prompt == case.render(case.target_tokens * 4)
        station = case.needle.split(":")[0]
        assert prompt.count(station + ":") == 1
        assert prompt.index(case.needle) / len(prompt) == pytest.approx(case.depth, abs=0.015)
        assert case.expected["seal"] in case.needle
        assert case.expected["seal"] not in case.task


@pytest.mark.parametrize(
    ("text", "finish", "reason"),
    [
        ('{"result":[9,6]}', "length", "truncated"),
        ("   ", "stop", "empty"),
        ('```json\n{"result":[9,6]}\n```', "stop", "invalid JSON"),
        ('{"result":[9,6]} done', "stop", "invalid JSON"),
        ('{"result":[9,6]}', None, "finish_reason"),
        ('{"result":[9,6]}', "content_filter", "finish_reason"),
        ('{"result":[1],"result":[9,6]}', "stop", "duplicate JSON key"),
        ('{"result":[NaN,6]}', "stop", "invalid JSON"),
        ('{"result":[Infinity,6]}', "stop", "invalid JSON"),
        ('{"result":[9,true]}', "stop", "expected integer"),
        ('{"result":[9,6],"note":"ok"}', "stop", "disallowed"),
        ('{"result":[6,9]}', "stop", "expected value"),
        ('{"result":[9,6.000000000000000000000001]}', "stop", "expected integer"),
        ('{"result":[9,6.000000000000000000000000]}', "stop", "ok"),
        ('{"result": "[9, 6]"}', "stop", "expected array"),
        ('__import__("os").system("true")', "stop", "invalid JSON"),
    ],
)
def test_strict_response_grading(text, finish, reason):
    passed, message = grade(by_id["python-slice"], text, finish)
    assert passed is (reason == "ok")
    assert reason in message


def test_schema_uses_json_equality_recursively_for_enums():
    schema = {"enum": [{"codes": [0]}, True]}
    assert validate_json_schema_manual(schema, {"codes": [0.0]})[0]
    assert not validate_json_schema_manual(schema, {"codes": [False]})[0]
    assert not validate_json_schema_manual(schema, 1)[0]


def test_nested_required_keys_types_and_bounds():
    schema = by_id["manifest"].schema
    for contents, reason in [
        ([{"item": "pin"}], "missing 'quantity'"),
        ([{"quantity": 2, "item": "pin", "when": None}], "disallowed"),
        ([{"item": "", "quantity": 2}], "string too short"),
        ([{"item": "pin", "quantity": -5}], "outside bounds"),
        ([{"item": "pin", "quantity": True}], "expected integer"),
    ]:
        passed, message = validate_json_schema_manual(schema, {"shipment": "Argo", "contents": contents})
        assert not passed
        assert "$.contents[0]" in message
        assert reason in message


def test_nullables_and_semantic_extraction():
    case = by_id["handoff"]
    good = json.dumps(case.expected)
    assert grade(case, good, "stop")[0]
    for backup in (False, "", "null", "Nia"):
        broken = dict(case.expected, backup=backup)
        assert not grade(case, json.dumps(broken), "stop")[0]
    wrong_fact = dict(by_id["incident"].expected, severity="low")
    assert not grade(by_id["incident"], json.dumps(wrong_fact), "stop")[0]
    assert not validate_json_schema_manual({"type": "number"}, float("inf"))[0]


def test_additional_properties_schema_and_unsupported_keywords():
    schema = {"type": "object", "additionalProperties": {"type": "string"}}
    assert validate_json_schema_manual(schema, {"x": "ok"})[0]
    assert not validate_json_schema_manual(schema, {"x": 4})[0]
    assert not validate_json_schema_manual({"pattern": "^a"}, "abc")[0]


class FakeClient:
    def __init__(self, errors):
        self.errors = errors

    def complete(self, prompt, max_tokens):
        assert max_tokens == 256
        case_id = re.match(r"Public gate v1 / (.+)\n", prompt)[1]
        case = by_id[case_id]
        response = dict(
            text=json.dumps(case.expected), finish_reason="stop", prompt_tokens=case.target_tokens or 76,
            prompt_sha256="test-prompt-hash", completion_tokens=12,
            cache_n=0, error=None, http_status=200, nonce=f"nonce-{case.id}", size_attempts=[],
        )
        response.update(self.errors.get(case_id, {}))
        return SimpleNamespace(**response)

    def complete_sized(self, target_tokens, render, max_tokens):
        return self.complete(render(target_tokens * 4), max_tokens)


@pytest.mark.parametrize(
    ("failures", "tier"),
    [(0, "L1_PROD"), (1, "L1_PROD"), (2, "L2_CAVEAT"), (3, "L2_CAVEAT"), (4, "DQ"), (20, "DQ")],
)
def test_gate_thresholds_and_fixed_denominator(failures, tier):
    errors = {c.id: {"finish_reason": "length"} for c in CASES[:failures]}
    receipt = run_quality(FakeClient(errors))
    assert receipt["passed"] == 20 - failures
    assert receipt["total"] == 20
    assert receipt["pass_rate"] == (20 - failures) / 20
    assert receipt["tier"] == tier
    assert [r["id"] for r in receipt["cases"]] == [c.id for c in CASES]


def test_rejected_context_and_cache_hit_fail_even_with_correct_text():
    errors = {
        "ledger-5": {"http_status": 422, "error": "context exceeds maximum"},
        "audit": {"cache_n": 4},
    }
    result = run_quality(FakeClient(errors))
    rows = {r["id"]: r for r in result["cases"]}
    assert result["passed"] == 18
    assert rows["ledger-5"]["reason"] == "context exceeds maximum"
    assert rows["ledger-5"]["http_status"] == 422
    assert rows["ledger-5"]["target_tokens"] == 32768
    assert "cache hit" in rows["audit"]["reason"]
