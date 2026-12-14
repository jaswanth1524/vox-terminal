from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from dictate.latency import LatencyHistory, LatencySample


class LatencyHistoryTests(unittest.TestCase):
    @staticmethod
    def sample(engine: str = "parakeet", total: float = 100.0) -> LatencySample:
        return LatencySample(
            engine=engine,
            audio_ms=1_000,
            finalize_ms=5,
            inference_ms=total - 10,
            postprocess_ms=2,
            paste_ms=3,
            total_ms=total,
        )

    def test_renders_nearest_rank_percentiles(self) -> None:
        history = LatencyHistory()
        for total in (100.0, 200.0, 300.0, 400.0, 2_000.0):
            history.add(self.sample(total=total))

        report = history.render()

        self.assertIn("Release-to-paste p50: 300 ms", report)
        self.assertIn("Release-to-paste p95: 2000 ms", report)
        self.assertIn("parakeet (5): total p50/p95 300/2000 ms", report)
        self.assertIn("Latest engine: parakeet", report)

    def test_persists_capped_samples_across_instances(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            history = LatencyHistory(max_size=2, storage_path=path)
            history.add(self.sample(engine="whisper", total=500))
            history.add(self.sample(engine="parakeet", total=200))
            history.add(self.sample(engine="parakeet", total=100))

            restored = LatencyHistory(max_size=2, storage_path=path)

            self.assertEqual(
                [(sample.engine, sample.total_ms) for sample in restored.samples()],
                [("parakeet", 200.0), ("parakeet", 100.0)],
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(payload["version"], 1)
            self.assertNotIn("transcript", path.read_text(encoding="utf-8"))

    def test_clear_removes_samples_and_storage(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            history = LatencyHistory(storage_path=path)
            history.add(self.sample())

            history.clear()

            self.assertEqual(history.samples(), ())
            self.assertFalse(path.exists())

    def test_invalid_storage_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            path.write_text('{"version":1,"samples":[{"engine":"whisper"}]}', encoding="utf-8")

            with self.assertLogs(level="WARNING"):
                history = LatencyHistory(storage_path=path)

            self.assertEqual(history.samples(), ())

    def test_lifetime_totals_outlive_the_sample_cap_and_reset_on_clear(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            history = LatencyHistory(max_size=2, storage_path=path)
            for _ in range(5):
                history.add(replace(self.sample(), audio_ms=30_000))

            restored = LatencyHistory(max_size=2, storage_path=path)
            self.assertEqual(restored.totals(), (5, 2.5))
            self.assertIn("Dictations: 5 (2.5 min of audio)", restored.render())
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(set(payload["totals"]), {"dictations", "audio_ms"})

            restored.clear()
            self.assertEqual(restored.totals(), (0, 0.0))

    def test_files_without_totals_start_from_their_samples(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            history = LatencyHistory(storage_path=path)
            history.add(replace(self.sample(), audio_ms=60_000))
            payload = json.loads(path.read_text(encoding="utf-8"))
            del payload["totals"]
            path.write_text(json.dumps(payload), encoding="utf-8")

            self.assertEqual(LatencyHistory(storage_path=path).totals(), (1, 1.0))

    def test_queue_wait_round_trips_and_renders(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            history = LatencyHistory(storage_path=path)
            history.add(replace(self.sample(), queue_ms=12.5))

            restored = LatencyHistory(storage_path=path)

            self.assertEqual(restored.samples()[0].queue_ms, 12.5)
            self.assertIn("Queue wait p50/p95: 12/12 ms", restored.render())

    def test_samples_written_before_queue_wait_still_load(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            LatencyHistory(storage_path=path).add(self.sample())
            payload = json.loads(path.read_text(encoding="utf-8"))
            for raw in payload["samples"]:
                del raw["queue_ms"]
            path.write_text(json.dumps(payload), encoding="utf-8")

            restored = LatencyHistory(storage_path=path)

            self.assertEqual(len(restored.samples()), 1)
            self.assertEqual(restored.samples()[0].queue_ms, 0.0)

    def test_invalid_queue_wait_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            LatencyHistory(storage_path=path).add(self.sample())
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["samples"][0]["queue_ms"] = -1
            path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertLogs(level="WARNING"):
                restored = LatencyHistory(storage_path=path)

            self.assertEqual(restored.samples(), ())

    def test_background_writes_land_after_flush(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            history = LatencyHistory(storage_path=path, background=True)
            for total in (100.0, 200.0, 300.0):
                history.add(self.sample(total=total))

            self.assertTrue(history.flush())

            restored = LatencyHistory(storage_path=path)
            self.assertEqual([s.total_ms for s in restored.samples()], [100.0, 200.0, 300.0])
            self.assertEqual(restored.totals()[0], 3)

    def test_background_add_does_not_wait_for_the_disk(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            history = LatencyHistory(storage_path=path, background=True)
            release = threading.Event()
            writes: list[str] = []

            def slow_write(_path: Path, payload: str) -> None:
                release.wait(5)
                writes.append(payload)

            with mock.patch("dictate.latency.atomic_write_text", side_effect=slow_write):
                started = time.monotonic()
                history.add(self.sample())
                history.add(self.sample())
                elapsed = time.monotonic() - started
                self.assertFalse(history.flush(timeout=0.05))
                release.set()
                self.assertTrue(history.flush())

            self.assertLess(elapsed, 1.0)
            # Coalesced: never more writes than adds, and the last one holds both.
            self.assertLessEqual(len(writes), 2)
            self.assertEqual(len(json.loads(writes[-1])["samples"]), 2)

    def test_clear_wins_over_a_pending_background_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            history = LatencyHistory(storage_path=path, background=True)
            history.add(self.sample())
            history.clear()

            self.assertTrue(history.flush())

            self.assertFalse(path.exists())
            self.assertEqual(LatencyHistory(storage_path=path).samples(), ())

    def test_flush_without_pending_writes_returns_immediately(self) -> None:
        self.assertTrue(LatencyHistory(background=True).flush(timeout=0))


if __name__ == "__main__":
    unittest.main()
