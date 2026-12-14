from __future__ import annotations

import gc
import math
import unittest

from dictate.config import (
    MAX_NORMALIZED_SPOKEN_PHRASE_LENGTH,
    AppConfig,
    validate_config,
)
from dictate.postprocess import TranscriptPostprocessor
from dictate.postprocess_benchmark import (
    BENCHMARK_MACRO_COUNT,
    BENCHMARK_NEAR_MISS_COUNT,
    BENCHMARK_RULE_COUNT,
    BENCHMARK_SHARED_PREFIX_LENGTH,
    POSTPROCESS_P95_BUDGET_MS,
    REJECTED_OUTPUT_HEAVY_RULE_COUNT,
    REJECTED_OUTPUT_HEAVY_TRANSCRIPT_CHARACTERS,
    benchmark_postprocessor,
    build_rejected_output_heavy_fixture,
    build_worst_case_fixture,
)


class PostprocessBenchmarkTests(unittest.TestCase):
    def test_worst_case_fixture_exercises_capped_shared_prefixes(self) -> None:
        rules, macros, transcript, expected_suffix = build_worst_case_fixture()
        shared_prefix = rules[0].spoken[:BENCHMARK_SHARED_PREFIX_LENGTH]
        longest_length = max(len(rule.spoken) for rule in rules)

        self.assertEqual(len(rules), BENCHMARK_RULE_COUNT)
        self.assertEqual(len(macros), BENCHMARK_MACRO_COUNT)
        self.assertTrue(all(rule.spoken.startswith(shared_prefix) for rule in rules))
        self.assertEqual(longest_length, MAX_NORMALIZED_SPOKEN_PHRASE_LENGTH)
        self.assertEqual(
            sum(len(rule.spoken) == longest_length for rule in rules),
            1,
        )
        self.assertEqual(
            transcript.split().count(f"{shared_prefix}miss"),
            BENCHMARK_NEAR_MISS_COUNT,
        )
        self.assertGreaterEqual(len(transcript), 1_900)
        self.assertLessEqual(len(transcript), 2_200)

        processed = TranscriptPostprocessor(
            replacement_rules=rules,
            voice_macros=macros,
        ).process(transcript)
        self.assertEqual(
            processed,
            f"{transcript.removesuffix(rules[-1].spoken)}{expected_suffix}",
        )

    def test_records_repeatable_percentiles(self) -> None:
        ticks = iter((0, 1_000_000, 1_000_000, 3_000_000))

        result = benchmark_postprocessor(
            TranscriptPostprocessor(),
            "hello",
            iterations=2,
            clock_ns=lambda: next(ticks),
        )

        self.assertEqual(result.samples_ms, (1.0, 2.0))
        self.assertEqual(result.p50_ms, 1.0)
        self.assertEqual(result.p95_ms, 2.0)
        self.assertTrue(result.passed)

    def test_output_heavy_punctuation_shape_is_rejected_and_inert(self) -> None:
        rules, transcript = build_rejected_output_heavy_fixture()

        self.assertEqual(len(rules), REJECTED_OUTPUT_HEAVY_RULE_COUNT)
        self.assertEqual(
            len(transcript),
            REJECTED_OUTPUT_HEAVY_TRANSCRIPT_CHARACTERS,
        )
        with self.assertRaisesRegex(ValueError, "letter or number"):
            validate_config(AppConfig(replacement_rules=rules))
        self.assertEqual(
            TranscriptPostprocessor(replacement_rules=rules).process(transcript),
            transcript,
        )

    def test_defaults_to_local_budget(self) -> None:
        ticks = iter((0, 3_000_000))

        result = benchmark_postprocessor(
            TranscriptPostprocessor(),
            "hello",
            iterations=1,
            clock_ns=lambda: next(ticks),
        )

        self.assertEqual(result.budget_ms, POSTPROCESS_P95_BUDGET_MS)
        self.assertFalse(result.passed)

    def test_honors_overridden_budget(self) -> None:
        ticks = iter((0, 3_000_000))

        result = benchmark_postprocessor(
            TranscriptPostprocessor(),
            "hello",
            iterations=1,
            budget_ms=10.0,
            clock_ns=lambda: next(ticks),
        )

        self.assertEqual(result.budget_ms, 10.0)
        self.assertTrue(result.passed)

    def test_rejects_invalid_budget(self) -> None:
        for budget in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(budget=budget), self.assertRaisesRegex(ValueError, "budget_ms"):
                benchmark_postprocessor(TranscriptPostprocessor(), "hello", budget_ms=budget)

    def test_restores_garbage_collector_state(self) -> None:
        self.assertTrue(gc.isenabled())
        benchmark_postprocessor(TranscriptPostprocessor(), "hello", iterations=1)
        self.assertTrue(gc.isenabled())

        gc.disable()
        try:
            benchmark_postprocessor(TranscriptPostprocessor(), "hello", iterations=1)
            self.assertFalse(gc.isenabled())
        finally:
            gc.enable()

    def test_rejects_non_positive_iterations(self) -> None:
        with self.assertRaisesRegex(ValueError, "iterations"):
            benchmark_postprocessor(TranscriptPostprocessor(), "hello", iterations=0)


if __name__ == "__main__":
    unittest.main()
