from __future__ import annotations

import json
import logging
import math
import threading
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .fileio import atomic_write_text


@dataclass(frozen=True)
class LatencySample:
    engine: str
    audio_ms: float
    finalize_ms: float
    inference_ms: float
    postprocess_ms: float
    paste_ms: float
    total_ms: float


class LatencyHistory:
    def __init__(
        self,
        max_size: int = 100,
        *,
        storage_path: Path | None = None,
    ) -> None:
        self._samples: deque[LatencySample] = deque(maxlen=max_size)
        # Lifetime counters; unlike samples they are never capped. Numbers only.
        self._dictations = 0
        self._audio_ms = 0.0
        self._lock = threading.Lock()
        self._storage_path = storage_path
        if storage_path is not None:
            self._load()

    def add(self, sample: LatencySample) -> None:
        with self._lock:
            self._samples.append(sample)
            self._dictations += 1
            self._audio_ms += max(0.0, sample.audio_ms)
            self._persist()

    def totals(self) -> tuple[int, float]:
        """(dictation count, minutes of audio) since the data was last reset."""

        with self._lock:
            return self._dictations, self._audio_ms / 60_000

    def samples(self) -> tuple[LatencySample, ...]:
        with self._lock:
            return tuple(self._samples)

    def clear(self) -> None:
        with self._lock:
            self._samples.clear()
            self._dictations = 0
            self._audio_ms = 0.0
            if self._storage_path is None:
                return
            try:
                self._storage_path.unlink(missing_ok=True)
            except OSError as exc:
                logging.warning("Could not clear latency data: %s", exc)

    def render(self) -> str:
        samples = self.samples()
        if not samples:
            return "No latency samples yet."
        totals = sorted(sample.total_ms for sample in samples)
        inference = sorted(sample.inference_ms for sample in samples)
        dictations, minutes = self.totals()
        lines = [
            f"Dictations: {dictations} ({minutes:.1f} min of audio)",
            f"Samples: {len(samples)}",
            f"Release-to-paste p50: {_percentile(totals, 50):.0f} ms",
            f"Release-to-paste p95: {_percentile(totals, 95):.0f} ms",
            f"Inference p50: {_percentile(inference, 50):.0f} ms",
            f"Inference p95: {_percentile(inference, 95):.0f} ms",
            "",
            "By engine:",
        ]
        for engine in sorted({sample.engine for sample in samples}):
            engine_samples = [sample for sample in samples if sample.engine == engine]
            engine_totals = sorted(sample.total_ms for sample in engine_samples)
            engine_inference = sorted(sample.inference_ms for sample in engine_samples)
            lines.append(
                f"{engine} ({len(engine_samples)}): total p50/p95 "
                f"{_percentile(engine_totals, 50):.0f}/{_percentile(engine_totals, 95):.0f} ms; "
                f"inference p50/p95 {_percentile(engine_inference, 50):.0f}/"
                f"{_percentile(engine_inference, 95):.0f} ms"
            )
        lines.extend(["", f"Latest engine: {samples[-1].engine}"])
        return "\n".join(lines)

    def _load(self) -> None:
        if self._storage_path is None or not self._storage_path.exists():
            return
        try:
            payload = json.loads(self._storage_path.read_text(encoding="utf-8"))
            raw_samples = payload.get("samples", [])
            if payload.get("version") != 1 or not isinstance(raw_samples, list):
                raise ValueError("unsupported latency data format")
            for raw_sample in raw_samples:
                self._samples.append(_parse_sample(raw_sample))
            totals = payload.get("totals")
            if isinstance(totals, dict):
                dictations = totals.get("dictations")
                audio_ms = totals.get("audio_ms")
                if not isinstance(dictations, int) or not isinstance(audio_ms, int | float):
                    raise ValueError("invalid totals")
                self._dictations, self._audio_ms = max(0, dictations), max(0.0, float(audio_ms))
            else:
                # Files written before totals existed: start from what they hold.
                self._dictations = len(self._samples)
                self._audio_ms = sum(sample.audio_ms for sample in self._samples)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self._samples.clear()
            self._dictations = 0
            self._audio_ms = 0.0
            logging.warning("Ignoring invalid latency data in %s: %s", self._storage_path, exc)

    def _persist(self) -> None:
        if self._storage_path is None:
            return
        payload = {
            "version": 1,
            "samples": [asdict(sample) for sample in self._samples],
            "totals": {"dictations": self._dictations, "audio_ms": round(self._audio_ms, 1)},
        }
        try:
            atomic_write_text(self._storage_path, json.dumps(payload, separators=(",", ":")))
        except OSError as exc:
            logging.warning("Could not persist latency data: %s", exc)


def _parse_sample(raw_sample: Any) -> LatencySample:
    if not isinstance(raw_sample, dict):
        raise ValueError("latency sample must be an object")
    engine = raw_sample.get("engine")
    if not isinstance(engine, str) or not engine:
        raise ValueError("latency sample engine must be a non-empty string")
    values: dict[str, float] = {}
    for field_name in (
        "audio_ms",
        "finalize_ms",
        "inference_ms",
        "postprocess_ms",
        "paste_ms",
        "total_ms",
    ):
        value = raw_sample.get(field_name)
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"latency sample {field_name} must be a finite non-negative number")
        values[field_name] = float(value)
    return LatencySample(engine=engine, **values)


def _percentile(values: list[float], percentile: int) -> float:
    if not values:
        return 0.0
    index = max(0, math.ceil(percentile / 100 * len(values)) - 1)
    return values[index]
