from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from dictate.config import AppConfig
from dictate.engines import TRIM_MARGIN_SECONDS, ParakeetEngine, build_engine, trim_silence
from dictate.transcriber import ModelUnavailableError, Transcriber


class EngineTests(unittest.TestCase):
    def test_builds_deterministic_whisper_engine(self) -> None:
        with mock.patch("dictate.model_manager.resolve_cached_model", return_value=None):
            engine = build_engine(AppConfig(engine="whisper"))

        self.assertIsInstance(engine, Transcriber)
        self.assertEqual(engine.temperature, 0.0)

    def test_build_engine_uses_resolved_local_snapshot(self) -> None:
        with mock.patch(
            "dictate.model_manager.resolve_cached_model",
            return_value="/cache/parakeet/snapshot",
        ):
            engine = build_engine(AppConfig(engine="parakeet"))

        self.assertEqual(engine.model, "/cache/parakeet/snapshot")
        self.assertEqual(engine.quantization_bits, 3)

    def test_parakeet_quantizes_before_warmup(self) -> None:
        backend = SimpleNamespace(preprocessor_config=SimpleNamespace(sample_rate=16_000))
        events: list[str] = []
        engine = ParakeetEngine(
            model="local/parakeet",
            quantization_bits=4,
            loader=lambda _model: backend,
            quantize_impl=lambda loaded, bits: events.append(
                f"quantize:{loaded is backend}:{bits}"
            ),
            transcribe_impl=lambda _loaded, _audio, _beam_size: events.append("warm") or "",
        )

        engine.load()

        self.assertEqual(events, ["quantize:True:4", "warm", "warm", "warm"])

    def test_parakeet_warms_once_and_transcribes_arrays(self) -> None:
        backend = SimpleNamespace(preprocessor_config=SimpleNamespace(sample_rate=16_000))
        seen_sizes: list[int] = []
        engine = ParakeetEngine(
            model="local/parakeet",
            loader=lambda _model: backend,
            transcribe_impl=lambda loaded, audio, _beam_size: (
                seen_sizes.append(audio.size) or f"text:{loaded is backend}"
            ),
        )

        engine.load()
        text = engine.transcribe(np.ones(800, dtype=np.float32))

        self.assertEqual(text, "text:True")
        # Warm-up at 2/4/8 s; dictation itself is not padded to a fixed length.
        self.assertEqual(seen_sizes, [32_000, 64_000, 128_000, 800])

    def test_parakeet_caps_the_mlx_buffer_cache_before_loading(self) -> None:
        backend = SimpleNamespace(preprocessor_config=SimpleNamespace(sample_rate=16_000))
        events: list[str] = []
        engine = ParakeetEngine(
            model="local/parakeet",
            loader=lambda _model: events.append("load") or backend,
            limit_cache=lambda: events.append("limit"),
            transcribe_impl=lambda _b, _a, _beam: "",
        )

        engine.load()

        self.assertEqual(events[:2], ["limit", "load"])

    def test_cache_limit_uses_mlx(self) -> None:
        from dictate.engines import MLX_CACHE_LIMIT_BYTES, _limit_mlx_cache

        fake_mx = SimpleNamespace(set_cache_limit=mock.Mock())
        with mock.patch.dict(
            "sys.modules", {"mlx.core": fake_mx, "mlx": SimpleNamespace(core=fake_mx)}
        ):
            _limit_mlx_cache()

        fake_mx.set_cache_limit.assert_called_once_with(MLX_CACHE_LIMIT_BYTES)

    def test_parakeet_releases_backend_and_can_reload(self) -> None:
        backend = SimpleNamespace(preprocessor_config=SimpleNamespace(sample_rate=16_000))
        loads: list[str] = []
        engine = ParakeetEngine(
            model="local/parakeet",
            loader=lambda model: loads.append(model) or backend,
            transcribe_impl=lambda _loaded, _audio, _beam_size: "text",
        )
        engine.load()

        engine.close()
        engine.load()

        self.assertEqual(loads, ["local/parakeet", "local/parakeet"])

    def test_failed_warmup_leaves_engine_unloaded_for_retry(self) -> None:
        backend = SimpleNamespace(preprocessor_config=SimpleNamespace(sample_rate=16_000))
        loads: list[str] = []
        attempts = {"warm": 0}

        def transcribe(_loaded: object, _audio: np.ndarray, _beam: int) -> str:
            attempts["warm"] += 1
            if attempts["warm"] == 1:
                raise RuntimeError("metal compile failed")
            return "text"

        engine = ParakeetEngine(
            model="local/parakeet",
            loader=lambda model: loads.append(model) or backend,
            transcribe_impl=transcribe,
        )

        with self.assertRaisesRegex(RuntimeError, "metal compile failed"):
            engine.load()
        self.assertIsNone(engine._backend)

        engine.load()

        self.assertIs(engine._backend, backend)
        self.assertEqual(loads, ["local/parakeet", "local/parakeet"])

    def test_parakeet_refuses_to_reload_from_transcribe_after_close(self) -> None:
        backend = SimpleNamespace(preprocessor_config=SimpleNamespace(sample_rate=16_000))
        loads: list[str] = []
        engine = ParakeetEngine(
            model="local/parakeet",
            loader=lambda model: loads.append(model) or backend,
            transcribe_impl=lambda _loaded, _audio, _beam_size: "text",
        )
        engine.load()
        engine.close()

        with self.assertRaises(ModelUnavailableError):
            engine.transcribe(np.ones(800, dtype=np.float32))

        self.assertEqual(loads, ["local/parakeet"])

    def test_long_clip_releases_mlx_cache(self) -> None:
        backend = SimpleNamespace(preprocessor_config=SimpleNamespace(sample_rate=16_000))
        engine = ParakeetEngine(
            model="local/parakeet",
            loader=lambda _model: backend,
            transcribe_impl=lambda _loaded, _audio, _beam: "text",
        )
        engine.load()

        with mock.patch("dictate.engines._clear_mlx_cache") as clear:
            engine.transcribe(np.zeros(16_000 * 5, dtype=np.float32))
            clear.assert_not_called()
            engine.transcribe(np.zeros(16_000 * 40, dtype=np.float32))
            clear.assert_called_once_with()


class TrimSilenceTests(unittest.TestCase):
    SR = 16_000

    def _clip(self, lead: float, speech: float, trail: float) -> np.ndarray:
        return np.concatenate(
            [
                np.full(int(lead * self.SR), 0.001, dtype=np.float32),
                np.full(int(speech * self.SR), 0.1, dtype=np.float32),
                np.full(int(trail * self.SR), 0.001, dtype=np.float32),
            ]
        )

    def test_trims_to_speech_plus_margin(self) -> None:
        trimmed = trim_silence(self._clip(0.5, 1.0, 1.2), self.SR, voiced_rms=0.01)

        expected = int((1.0 + 2 * TRIM_MARGIN_SECONDS) * self.SR)
        self.assertEqual(trimmed.size, expected)
        self.assertTrue(np.all(trimmed[: int(TRIM_MARGIN_SECONDS * self.SR)] == np.float32(0.001)))

    def test_margin_is_clamped_at_the_edges(self) -> None:
        clip = self._clip(0.0, 1.0, 0.02)
        self.assertEqual(trim_silence(clip, self.SR, voiced_rms=0.01).size, clip.size)

    def test_silence_or_disabled_trim_returns_audio_unchanged(self) -> None:
        silent = np.full(self.SR, 0.001, dtype=np.float32)
        self.assertIs(trim_silence(silent, self.SR, voiced_rms=0.01), silent)
        clip = self._clip(0.5, 1.0, 0.5)
        self.assertIs(trim_silence(clip, self.SR, voiced_rms=None), clip)

    def test_engine_trims_before_inference(self) -> None:
        backend = SimpleNamespace(preprocessor_config=SimpleNamespace(sample_rate=16_000))
        seen: list[int] = []
        engine = ParakeetEngine(
            model="local/parakeet",
            loader=lambda _model: backend,
            transcribe_impl=lambda _b, audio, _beam: seen.append(audio.size) or "",
        )
        engine.load()
        engine.transcribe(self._clip(0.5, 1.0, 1.2))

        self.assertEqual(seen[-1], int((1.0 + 2 * TRIM_MARGIN_SECONDS) * self.SR))

    def test_build_engine_derives_trim_threshold_from_config(self) -> None:
        with mock.patch("dictate.model_manager.resolve_cached_model", return_value=None):
            engine = build_engine(AppConfig(engine="parakeet", silence_rms_threshold=0.004))

        self.assertAlmostEqual(engine.trim_rms_threshold, 0.02)  # type: ignore[union-attr]


if __name__ == "__main__":
    unittest.main()
