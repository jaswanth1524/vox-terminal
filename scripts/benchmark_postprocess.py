#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json

from dictate.config import AppConfig, validate_config
from dictate.postprocess import TranscriptPostprocessor
from dictate.postprocess_benchmark import (
    BENCHMARK_NEAR_MISS_COUNT,
    BENCHMARK_SHARED_PREFIX_LENGTH,
    POSTPROCESS_P95_BUDGET_MS,
    benchmark_postprocessor,
    build_rejected_output_heavy_fixture,
    build_worst_case_fixture,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark deterministic transcript rules")
    parser.add_argument("--iterations", type=int, default=1_000)
    parser.add_argument(
        "--budget-ms",
        type=float,
        default=POSTPROCESS_P95_BUDGET_MS,
        help="p95 budget in milliseconds; CI raises it for slower shared runners",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rules, macros, transcript, expected_suffix = build_worst_case_fixture()
    processor = TranscriptPostprocessor(
        replacement_rules=rules,
        voice_macros=macros,
    )
    if not processor.process(transcript).endswith(expected_suffix):
        raise RuntimeError("worst-case replacement fixture did not match")

    result = benchmark_postprocessor(
        processor,
        transcript,
        iterations=args.iterations,
        budget_ms=args.budget_ms,
    )
    rejected_rules, rejected_transcript = build_rejected_output_heavy_fixture()
    try:
        validate_config(AppConfig(replacement_rules=rejected_rules))
    except ValueError as exc:
        if "letter or number" not in str(exc):
            raise RuntimeError("unexpected output-heavy rule validation error") from exc
    else:
        raise RuntimeError("output-heavy punctuation-only rules were not rejected")
    rejected_processor = TranscriptPostprocessor(replacement_rules=rejected_rules)
    if rejected_processor.process(rejected_transcript) != rejected_transcript:
        raise RuntimeError("rejected rules remained active in the runtime matcher")
    rejected_result = benchmark_postprocessor(
        rejected_processor,
        rejected_transcript,
        iterations=args.iterations,
        budget_ms=args.budget_ms,
    )
    passed = result.passed and rejected_result.passed
    payload = {
        "iterations": result.iterations,
        "rules": len(rules),
        "macros": len(macros),
        "near_misses": BENCHMARK_NEAR_MISS_COUNT,
        "shared_prefix_characters": BENCHMARK_SHARED_PREFIX_LENGTH,
        "longest_rule_characters": max(len(rule.spoken) for rule in rules),
        "transcript_characters": len(transcript),
        "p50_ms": result.p50_ms,
        "p95_ms": result.p95_ms,
        "rejected_output_heavy_p95_ms": rejected_result.p95_ms,
        "budget_ms": args.budget_ms,
        "passed": passed,
    }
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(
            f"postprocess: p50={result.p50_ms:.3f}ms p95={result.p95_ms:.3f}ms "
            f"budget={args.budget_ms:.1f}ms"
        )
        print(f"rejected output-heavy shape: p95={rejected_result.p95_ms:.3f}ms")
        print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
