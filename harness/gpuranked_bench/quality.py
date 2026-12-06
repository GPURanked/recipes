"""Version 1 of the public extraction, logic and long-context retrieval gate."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .client import Client


def _number(value: Any) -> bool:
    if isinstance(value, Decimal):
        return value.is_finite()
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _equal(left: Any, right: Any) -> bool:
    """Draft 2020-12 data-model equality. Booleans are distinct from numbers."""
    if _number(left) and _number(right):
        return left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    return left == right


def _matches_type(value: Any, kind: str) -> bool:
    if kind == "number":
        return _number(value)
    if kind == "integer":
        if isinstance(value, Decimal):
            return value.is_finite() and value == value.to_integral_value()
        return type(value) is int or (type(value) is float and value.is_integer())
    types = {"string": str, "null": type(None), "boolean": bool, "array": list, "object": dict}
    return type(value) is types.get(kind)


# The gate owns the schemas. All keywords it uses are implemented here.
_KEYWORDS = {
    "$schema", "type", "enum", "properties", "required", "additionalProperties",
    "items", "minItems", "maxItems", "minLength", "minimum", "maximum",
}


def _validate(schema: dict | bool, value: Any, path: str) -> None:
    if isinstance(schema, bool):
        if not schema:
            raise ValueError(f"{path}: disallowed by schema")
        return
    unknown = schema.keys() - _KEYWORDS
    if unknown:
        raise ValueError(f"unsupported schema keywords: {sorted(unknown)}")
    kinds = schema.get("type")
    if kinds is not None:
        if isinstance(kinds, str):
            kinds = [kinds]
        if not any(_matches_type(value, kind) for kind in kinds):
            raise ValueError(f"{path}: expected {' or '.join(kinds)}")
    if "enum" in schema and not any(_equal(value, entry) for entry in schema["enum"]):
        raise ValueError(f"{path}: value outside enum")
    if isinstance(value, dict):
        for name in schema.get("required", []):
            if name not in value:
                raise ValueError(f"{path}: missing {name!r}")
        fields = schema.get("properties", {})
        for name, item in value.items():
            child = fields.get(name, schema.get("additionalProperties", True))
            _validate(child, item, f"{path}.{name}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0) or len(value) > schema.get("maxItems", math.inf):
            raise ValueError(f"{path}: array length outside bounds")
        for index, item in enumerate(value):
            _validate(schema.get("items", True), item, f"{path}[{index}]")
    if isinstance(value, str) and len(value) < schema.get("minLength", 0):
        raise ValueError(f"{path}: string too short")
    if _number(value):
        if ("minimum" in schema and value < schema["minimum"]) or (
            "maximum" in schema and value > schema["maximum"]
        ):
            raise ValueError(f"{path}: number outside bounds")


def validate_json_schema_manual(schema: dict | bool, instance: Any) -> tuple[bool, str]:
    """Validate a parsed JSON instance with the Draft 2020-12 keywords used by the gate."""
    try:
        _validate(schema, instance, "$")
    except (ValueError, RecursionError) as exc:
        return False, str(exc)
    return True, "ok"


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_constant(token: str) -> None:
    raise ValueError(f"{token} is not a JSON number")


def _object(**fields: dict) -> dict:
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


def _array(items: dict) -> dict:
    return {"type": "array", "items": items}


_STRING = {"type": "string", "minLength": 1}
_NULLABLE_STRING = {"type": ["string", "null"], "minLength": 1}
_BOOL = {"type": "boolean"}
_INT = {"type": "integer"}
_COUNT = {"type": "integer", "minimum": 0}


def _archive(filler_chars: int, needle: str, depth: float) -> str:
    """Make decoy ledger entries with the same shape as the requested entry."""
    sites = ("reef", "quarry", "oak", "ridge", "dune", "delta", "basin")
    colors = ("green", "bronze", "blue", "ochre", "white")
    lines = []
    length = 0
    while length < filler_chars:
        i = len(lines)
        site = sites[i % len(sites)]
        color = colors[(i // len(sites)) % len(colors)]
        line = f"Station {site}-{1200 + i}: the courier accepted seal {color}-{510 + (i * 71) % 9000} at the desk.\n"
        lines.append(line)
        length += len(line)
    lines.insert(round(len(lines) * depth), needle + "\n")
    return "".join(lines)


@dataclass(frozen=True)
class Case:
    id: str
    category: str
    task: str
    schema: dict
    expected: dict
    target_tokens: int | None = None
    needle: str = ""
    depth: float = 0.0

    def render(self, filler_chars: int = 0) -> str:
        archive = _archive(filler_chars, self.needle, self.depth) if self.target_tokens else ""
        schema = json.dumps(self.schema, ensure_ascii=False, separators=(",", ":"))
        return (
            f"Public gate v1 / {self.id}\n{archive}{self.task}\n"
            f"Return only one JSON object matching this schema. Preserve spelling and order where requested.\n{schema}"
        )


_EXTRACTION = (
    Case(
        "incident", "extraction",
        "Incident report: service relay was unavailable for 17 minutes. The initial page said low, "
        "but the commander set final severity to high. Extract the service, outage_minutes and final severity.",
        _object(service=_STRING, outage_minutes=_COUNT, severity={"type": "string", "enum": ["low", "medium", "high"]}),
        {"service": "relay", "outage_minutes": 17, "severity": "high"},
    ),
    Case(
        "manifest", "extraction",
        "Shipment Argo contains 3 brass pins and 2 felt pads, in that order. "
        "Use the singular item names 'brass pin' and 'felt pad'.",
        _object(shipment=_STRING, contents=_array(_object(item=_STRING, quantity=_COUNT))),
        {"shipment": "Argo", "contents": [{"item": "brass pin", "quantity": 3}, {"item": "felt pad", "quantity": 2}]},
    ),
    Case(
        "release", "extraction",
        "Release note: Cedar is version 2.8.1. The canary is live, while the production rollout "
        "is pending. Extract project, version and whether production is live.",
        _object(project=_STRING, version=_STRING, production_live=_BOOL),
        {"project": "Cedar", "version": "2.8.1", "production_live": False},
    ),
    Case(
        "handoff", "extraction",
        "On-call handoff for Tuesday: primary is Inez. Backup has not been assigned. "
        "Record the shift day, primary, and backup (null if unassigned).",
        _object(day=_STRING, primary=_STRING, backup=_NULLABLE_STRING),
        {"day": "Tuesday", "primary": "Inez", "backup": None},
    ),
    Case(
        "thermometer", "extraction",
        "At the pier, probe F2 recorded a minimum of minus 3.5 Celsius. Its battery read 81 percent. "
        "The air forecast of 4 Celsius is unrelated.",
        _object(probe=_STRING, minimum_c={"type": "number"}, battery_pct={"type": "integer", "minimum": 0, "maximum": 100}),
        {"probe": "F2", "minimum_c": -3.5, "battery_pct": 81},
    ),
    Case(
        "ports", "extraction",
        "Firewall change on host elm: permit only TCP ports 443 and 8443. Port 80 was removed. "
        "Report the host and the allowed TCP ports in ascending order.",
        _object(host=_STRING, allowed_tcp=_array(_COUNT)),
        {"host": "elm", "allowed_tcp": [443, 8443]},
    ),
    Case(
        "purchase", "extraction",
        "Purchase request P-190 is for 48 units. The buyer obtained a quote; approval is still pending. "
        "The supplier did not give a shipping date. Return null for the missing date.",
        _object(request_id=_STRING, units=_COUNT, approved=_BOOL, ship_date=_NULLABLE_STRING),
        {"request_id": "P-190", "units": 48, "approved": False, "ship_date": None},
    ),
    Case(
        "parcel", "extraction",
        "A parcel travels from Reno to Boise. The return label says Salem, but that address is unused. "
        "Its measured mass was 750 grams.",
        _object(route=_object(origin=_STRING, destination=_STRING), grams=_COUNT),
        {"route": {"origin": "Reno", "destination": "Boise"}, "grams": 750},
    ),
    Case(
        "audit", "extraction",
        "The checklist for panel J7 passed grounding and labeling (in that order). Its insulation "
        "check failed. Copy the check names in source order under passed and failed.",
        _object(panel=_STRING, passed=_array(_STRING), failed=_array(_STRING)),
        {"panel": "J7", "passed": ["grounding", "labeling"], "failed": ["insulation"]},
    ),
    Case(
        "meeting", "extraction",
        "Scheduling correction: workshop Finch moves from room 12 at 09:10 to room 18 at 14:05. "
        "Extract the final room number and local start time as HH:MM.",
        _object(workshop=_STRING, room=_COUNT, local_start=_STRING),
        {"workshop": "Finch", "room": 18, "local_start": "14:05"},
    ),
)

_LOGIC = (
    Case(
        "python-slice", "logic",
        "In Python 3, x = [8, 3, 6, 1, 9, 4]. What is x[-2:0:-2]?",
        _object(result=_array(_INT)), {"result": [9, 6]},
    ),
    Case(
        "python-count", "logic",
        "In Python 3, counts = {}. For each ch in 'cacao', in order, run "
        "counts[ch] = counts.get(ch, 0) + 1. What is list(counts.values())?",
        _object(result=_array(_INT)), {"result": [2, 2, 1]},
    ),
    Case(
        "python-alias", "logic",
        "In Python 3 execute these statements in order:\na = [[0], [1]]\nb = a.copy()\n"
        "b[0].append(7)\nb[1] = [8]\nWhat is the final value of a?",
        _object(result=_array(_array(_INT))), {"result": [[0, 7], [1]]},
    ),
    Case(
        "sql-count", "logic",
        "SQL table L(k) has rows (1), (2), (3). R(k,v) has (1,4), (1,NULL), (2,0). "
        "What are the three counts in result order for "
        "SELECT COUNT(R.v) FROM L LEFT JOIN R ON L.k=R.k GROUP BY L.k ORDER BY L.k?",
        _object(result=_array(_COUNT)), {"result": [1, 1, 0]},
    ),
    Case(
        "sql-filter", "logic",
        "SQL table sales(team, units) contains ('red',3), ('blue',7), ('red',5), ('gold',NULL). "
        "List the returned team names in order for SELECT team FROM sales GROUP BY team "
        "HAVING SUM(units) >= 7 ORDER BY SUM(units) DESC, team ASC.",
        _object(result=_array(_STRING)), {"result": ["red", "blue"]},
    ),
)


def _retrieval(case_id: str, tokens: int, depth: float, station: str, seal: str) -> Case:
    return Case(
        case_id, "retrieval",
        f"Which seal did the courier accept at station {station}? Copy its full code.",
        _object(seal=_STRING), {"seal": seal}, tokens,
        f"Station {station}: the courier accepted seal {seal} at the desk.", depth,
    )


CASES = _EXTRACTION + _LOGIC + (
    _retrieval("ledger-1", 8192, 0.10, "reef-1411", "bronze-2605"),
    _retrieval("ledger-2", 8192, 0.50, "oak-1520", "blue-1384"),
    _retrieval("ledger-3", 8192, 0.90, "basin-1623", "green-1917"),
    _retrieval("ledger-4", 32768, 0.25, "ridge-1716", "ochre-2473"),
    _retrieval("ledger-5", 32768, 0.75, "delta-1839", "white-1266"),
)


def grade(case: Case, text: str, finish_reason: str | None) -> tuple[bool, str]:
    if finish_reason == "length":
        return False, "truncated (finish_reason=length)"
    if not text or not text.strip():
        return False, "empty reply"
    if finish_reason != "stop":
        return False, f"missing or unexpected finish_reason: {finish_reason!r}"
    try:
        value = json.loads(text, object_pairs_hook=_unique_keys, parse_float=Decimal, parse_constant=_reject_constant)
    except (ValueError, InvalidOperation, RecursionError) as exc:
        return False, f"invalid JSON: {exc}"
    valid, reason = validate_json_schema_manual(case.schema, value)
    if not valid:
        return False, reason
    if not _equal(value, case.expected):
        return False, "answer differs from expected value"
    return True, "ok"


def run_quality(client: Client) -> dict:
    """Run every case, including unsupported contexts in the fixed denominator."""
    results = []
    for case in CASES:
        if case.target_tokens:
            reply = client.complete_sized(case.target_tokens, case.render, max_tokens=256)
        else:
            reply = client.complete(case.render(), max_tokens=256)
        if reply.error:
            passed, reason = False, reply.error
        elif reply.cache_n not in (None, 0):
            passed, reason = False, f"cache hit: {reply.cache_n} tokens"
        else:
            passed, reason = grade(case, reply.text, reply.finish_reason)
        result = {
            "id": case.id, "category": case.category, "passed": passed, "reason": reason,
            "reply": reply.text, "finish_reason": reply.finish_reason, "http_status": reply.http_status,
            "nonce": reply.nonce, "prompt_sha256": reply.prompt_sha256,
            "prompt_tokens": reply.prompt_tokens, "completion_tokens": reply.completion_tokens,
            "cache_n": reply.cache_n,
        }
        if case.target_tokens:
            result.update(target_tokens=case.target_tokens, size_attempts=reply.size_attempts)
        results.append(result)
    passed_count = sum(row["passed"] for row in results)
    rate = passed_count / len(results)
    return {
        "version": "public-v1", "passed": passed_count, "total": len(results), "pass_rate": rate,
        "tier": "L1_PROD" if rate >= 0.95 else "L2_CAVEAT" if rate >= 0.85 else "DQ",
        "cases": results,
    }
