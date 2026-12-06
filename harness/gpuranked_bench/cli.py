"""Entry points for receipt generation and the four-leg comparison."""

import argparse
from datetime import datetime, timezone
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from uuid import uuid4

from . import __version__
from .abba import compare
from .recipe import load_metadata, recipe_document, render_yaml


def write_atomic(path: Path, data: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def bench(args):
    from .client import Client
    from .quality import run_quality
    from .runner import run_benchmark
    from .telemetry import Telemetry

    if args.emit_yaml and args.emit_yaml.resolve() == args.out.resolve():
        raise ValueError("--out and --emit-yaml must use different paths")
    destinations = [p.resolve() for p in (args.out, args.emit_yaml) if p]
    if args.recipe_meta and args.recipe_meta.resolve() in destinations:
        raise ValueError("output path would overwrite --recipe-meta")
    metadata = load_metadata(args.recipe_meta)
    api_key = None
    if args.api_key_env:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise ValueError(f"credential variable {args.api_key_env!r} is empty or unset")
    if not math.isfinite(args.timeout) or args.timeout <= 0 or not args.model.strip():
        raise ValueError("supply a positive finite --timeout and a nonempty --model")
    client = Client(args.url, args.model, api_key=api_key, timeout=args.timeout)
    started = utc_now()
    print("Measuring decode and cold prefill…", file=sys.stderr)
    monitor = Telemetry(args.url, remote=args.remote, gpu_ids=args.gpu_ids)
    with monitor:
        benchmark = run_benchmark(client, include_128k=args.include_128k)
    metrics = benchmark.pop("metrics")
    telemetry = monitor.summary(metrics["c1_decode_tok_s"], metrics["c8_agg_decode_tok_s"],
                                windows=benchmark["windows"])
    for k in ("mean_power_w", "peak_power_w", "peak_vram_mib",
              "c1_tok_s_per_watt", "c8_tok_s_per_watt"):
        metrics[k] = telemetry[k]
    print("Running the 20-case quality gate…", file=sys.stderr)
    quality = run_quality(client)
    receipt = {
        "schema_version": "gpuranked-bench/1", "harness_version": __version__,
        "run_id": str(uuid4()), "started_at": started, "finished_at": utc_now(),
        "url": args.url, "model": args.model, "hardware_probe": monitor.hardware["hardware_probe"],
        "hardware": monitor.hardware, "telemetry": telemetry, "metrics": metrics,
        "protocol": benchmark.pop("protocol"), "benchmark": benchmark, "quality": quality,
        "recipe_metadata": metadata,
    }
    write_atomic(args.out, json.dumps(receipt, indent=2, ensure_ascii=True, allow_nan=False) + "\n")
    print(f"{args.out}  {quality['tier']}  {quality['passed']}/{quality['total']}", file=sys.stderr)
    issues = []
    if args.emit_yaml:
        doc, issues = recipe_document(receipt, args.out)
        write_atomic(args.emit_yaml, render_yaml(doc, issues))
        print(f"{args.emit_yaml}  stage the receipt at public{doc['receipts'][0]['href']}", file=sys.stderr)
        for issue in issues:
            print(f"  {issue}", file=sys.stderr)
    core = ("c1_decode_tok_s", "c4_agg_decode_tok_s", "c8_agg_decode_tok_s", "prefill_8k_tok_s")
    missing = [key for key in core if metrics[key] is None]
    if missing:
        print("Unavailable primary measurements: " + ", ".join(missing), file=sys.stderr)
    return int(bool(issues or missing or quality["tier"] == "DQ"))


def abba(args):
    legs = []
    for path in (args.a1, args.b1, args.b2, args.a2):
        try:
            legs.append(json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal))
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
    report = compare(legs)
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(not report["passed"])


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gpuranked-bench",
        description="Measure an OpenAI-compatible inference server and run the public quality gate.",
        epilog="Use 'gpuranked-bench abba --help' to compare four saved receipts.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--url", required=True, help="server root, /v1 base URL or chat completions URL")
    parser.add_argument("--model", required=True, help="served model identifier")
    parser.add_argument("--out", type=Path, default=Path("receipt.json"), help="JSON output (default: receipt.json)")
    parser.add_argument("--emit-yaml", type=Path, metavar="FILE", help="also export a community recipe")
    parser.add_argument("--recipe-meta", type=Path, metavar="JSON",
                        help="operator-supplied recipe fields, including engine, modelRepo and launchCommand")
    parser.add_argument("--include-128k", action="store_true", help="also measure 131072-token prefill")
    parser.add_argument("--remote", action="store_true", help="suppress client hardware probes for a tunnel/proxy")
    parser.add_argument("--gpu-ids", help="comma-separated local NVIDIA indices used by this server")
    parser.add_argument("--timeout", type=float, default=300, help="request socket timeout in seconds (default: 300)")
    parser.add_argument("--api-key-env", metavar="NAME", help="read a bearer token from this environment variable")
    argv = list(sys.argv[1:] if argv is None else argv)
    action = bench
    if argv[:1] == ["abba"]:
        argv = argv[1:]
        parser = argparse.ArgumentParser(prog="gpuranked-bench abba",
            description="Compare receipt means and check strict separation of four cold legs.")
        for leg in ("a1", "b1", "b2", "a2"):
            parser.add_argument("--" + leg, required=True, type=Path, metavar="JSON")
        action = abba
    args = parser.parse_args(argv)
    try:
        return action(args)
    except (OSError, ValueError) as exc:
        print(f"{parser.prog}: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
