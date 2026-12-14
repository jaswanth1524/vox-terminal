from __future__ import annotations

import gc
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from .config import MAX_NORMALIZED_SPOKEN_PHRASE_LENGTH, PhraseRule
from .postprocess import TranscriptPostprocessor

POSTPROCESS_P95_BUDGET_MS = 2.0
BENCHMARK_RULE_COUNT = 100
BENCHMARK_MACRO_COUNT = 100
BENCHMARK_NEAR_MISS_COUNT = 15
BENCHMARK_SHARED_PREFIX_LENGTH = MAX_NORMALIZED_SPOKEN_PHRASE_LENGTH - 3
REJECTED_OUTPUT_HEAVY_RULE_COUNT = 100
REJECTED_OUTPUT_HEAVY_TRANSCRIPT_CHARACTERS = 1_900
ClockNs = Callable[[], int]


@dataclass(frozen=True)
class PostprocessBenchmark:
    iterations: int
    samples_ms: tuple[float, ...]
    budget_ms: float = POSTPROCESS_P95_BUDGET_MS

    @property
    def p50_ms(self) -> float:
        return _percentile(self.samples_ms, 50)

    @property
    def p95_ms(self) -> float:
        return _percentile(self.samples_ms, 95)

    @property
    def passed(self) -> bool:
        return self.p95_ms <= self.budget_ms


def build_worst_case_fixture() -> tuple[
    tuple[PhraseRule, ...],
    tuple[PhraseRule, ...],
    str,
    str,
]:
    """Build capped rules that repeatedly traverse a long shared matcher prefix."""

    shared_prefix = "p" * BENCHMARK_SHARED_PREFIX_LENGTH
    short_rules = tuple(
        PhraseRule(f"{shared_prefix}{index:02d}", f"TOKEN_{index}")
        for index in range(BENCHMARK_RULE_COUNT - 1)
    )
    longest_rule = PhraseRule(f"{shared_prefix}hit", "TOKEN_LONGEST")
    rules = (*short_rules, longest_rule)
    macros = tuple(
        PhraseRule(f"insert macro {index}", f"MACRO_{index}")
        for index in range(BENCHMARK_MACRO_COUNT)
    )

    near_miss = f"{shared_prefix}miss"
    transcript = " ".join([near_miss] * BENCHMARK_NEAR_MISS_COUNT + [longest_rule.spoken])
    return rules, macros, transcript, longest_rule.output


def build_rejected_output_heavy_fixture() -> tuple[tuple[PhraseRule, ...], str]:
    """Build the punctuation-only suffix pattern rejected by configuration."""

    rules = tuple(
        PhraseRule("!" * length, f"TOKEN_{length}")
        for length in range(1, REJECTED_OUTPUT_HEAVY_RULE_COUNT + 1)
    )
    return rules, "!" * REJECTED_OUTPUT_HEAVY_TRANSCRIPT_CHARACTERS


def benchmark_postprocessor(
    processor: TranscriptPostprocessor,
    transcript: str,
    *,
    iterations: int = 1_000,
    budget_ms: float = POSTPROCESS_P95_BUDGET_MS,
    clock_ns: ClockNs = time.perf_counter_ns,
) -> PostprocessBenchmark:
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if not math.isfinite(budget_ms) or budget_ms <= 0:
        raise ValueError("budget_ms must be a positive number")

    for _ in range(min(20, iterations)):
        processor.process(transcript)

    samples = []
    # Collector pauses are unrelated to the matcher and dominate tail noise.
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(iterations):
            started = clock_ns()
            processor.process(transcript)
            samples.append((clock_ns() - started) / 1_000_000)
    finally:
        if gc_was_enabled:
            gc.enable()
    return PostprocessBenchmark(
        iterations=iterations,
        samples_ms=tuple(samples),
        budget_ms=budget_ms,
    )


def _percentile(values: tuple[float, ...], target: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(target / 100 * len(ordered)) - 1)
    return ordered[index]
