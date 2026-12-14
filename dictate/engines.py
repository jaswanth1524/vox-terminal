from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .config import DEFAULT_PARAKEET_BEAM_SIZE, DEFAULT_SILENCE_RMS_THRESHOLD, AppConfig
from .mel import install_parakeet_librosa_shim
from .postprocess import VOICED_FRAME_RMS_FACTOR, voiced_span
from .transcriber import ModelUnavailableError, Transcriber, configure_offline_mode


class PreviewStream(Protocol):
    """Incremental, approximate transcription used only for the live preview."""

    def feed(self, audio: np.ndarray) -> str: ...

    def close(self) -> None: ...


class TranscriptionEngine(Protocol):
    name: str

    def load(self) -> None: ...

    def transcribe(self, audio: np.ndarray) -> str: ...

    def close(self) -> None: ...


EngineLoader = Callable[[str], Any]
ArrayTranscribeImpl = Callable[[Any, np.ndarray, int], str]
QuantizeImpl = Callable[[Any, int], None]


def _load_parakeet(model: str) -> Any:
    install_parakeet_librosa_shim()
    from parakeet_mlx import from_pretrained

    return from_pretrained(model)


def _transcribe_parakeet_array(backend: Any, audio: np.ndarray, beam_size: int) -> str:
    import mlx.core as mx
    from parakeet_mlx import Beam, DecodingConfig, Greedy
    from parakeet_mlx.audio import get_logmel

    # parakeet_mlx.audio.load_audio also returns float32; get_logmel relies on
    # that width when viewing complex FFT output.
    samples = mx.array(audio.astype(np.float32, copy=False)).astype(mx.float32)
    # Features are computed in float32, then handed to the bf16 model in its own
    # dtype: measured faster and no less accurate than float32 activations.
    mel = get_logmel(samples, backend.preprocessor_config).astype(mx.bfloat16)
    decoding = (
        Greedy()
        if beam_size == 1
        else Beam(
            beam_size=beam_size,
            length_penalty=0.013,
            patience=3.5,
            duration_reward=0.67,
        )
    )
    results = backend.generate(
        mel,
        decoding_config=DecodingConfig(decoding=decoding),
    )
    return str(results[0].text)


# Clips beyond this leave large MLX buffers cached (32 s at 16 kHz).
LONG_CLIP_SAMPLES = 16_000 * 32


# Cap on MLX's pool of freed GPU buffers. Unpadded clips come in every length,
# and an unbounded pool kept buffers for each (measured +3.7 GB over 360 clips);
# 128 MB measured no growth and no slowdown versus unbounded.
MLX_CACHE_LIMIT_BYTES = 128 * 1024 * 1024


def _limit_mlx_cache() -> None:
    try:
        import mlx.core as mx

        mx.set_cache_limit(MLX_CACHE_LIMIT_BYTES)
    except (ImportError, AttributeError, RuntimeError):
        pass


def _clear_mlx_cache() -> None:
    try:
        import mlx.core as mx

        mx.clear_cache()
    except (ImportError, RuntimeError):
        pass


def _quantize_parakeet(backend: Any, bits: int) -> None:
    import mlx.core as mx
    import mlx.nn as nn

    nn.quantize(backend, group_size=64, bits=bits)
    mx.eval(backend.parameters())
    gc.collect()
    mx.clear_cache()


@dataclass
class ParakeetEngine:
    model: str
    offline: bool = True
    beam_size: int = DEFAULT_PARAKEET_BEAM_SIZE
    quantization_bits: int | None = None
    loader: EngineLoader = _load_parakeet
    limit_cache: Callable[[], None] = _limit_mlx_cache
    transcribe_impl: ArrayTranscribeImpl = _transcribe_parakeet_array
    quantize_impl: QuantizeImpl = _quantize_parakeet
    # Leading/trailing audio quieter than this (frame RMS) is trimmed before
    # inference, keeping TRIM_MARGIN_SECONDS; None disables trimming.
    trim_rms_threshold: float | None = DEFAULT_SILENCE_RMS_THRESHOLD * VOICED_FRAME_RMS_FACTOR
    name: str = field(default="parakeet", init=False)
    _backend: Any | None = field(default=None, init=False)
    _closed: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        configure_offline_mode(offline=self.offline)

    def load(self) -> None:
        self._closed = False
        if self._backend is not None:
            return
        self.limit_cache()
        backend = self.loader(self.model)
        if self.quantization_bits is not None:
            self.quantize_impl(backend, self.quantization_bits)
        # Warm the Metal kernels at typical dictation lengths before reporting ready.
        for seconds in (2, 4, 8):
            self._transcribe_with(backend, np.zeros(16_000 * seconds, dtype=np.float32))
        # Publish only a fully quantized and warmed backend; a failure above leaves
        # the engine unloaded so the next load() retries from scratch.
        self._backend = backend

    def transcribe(self, audio: np.ndarray) -> str:
        if self._closed:
            raise ModelUnavailableError("Parakeet engine was closed; call load() first.")
        self.load()
        text = self._transcribe_array(audio)
        if audio.size > LONG_CLIP_SAMPLES:
            # Long clips leave large intermediate buffers in MLX's cache.
            _clear_mlx_cache()
        return text

    def open_preview(self) -> PreviewStream:
        """Start a streaming decode for the live preview.

        Uses the original attention so the shared model is never rewired; the
        final transcript still comes from a full pass over the recording.
        """

        if self._backend is None:
            raise ModelUnavailableError("Parakeet engine is not loaded.")
        return _ParakeetPreview(self._backend)

    def close(self) -> None:
        self._closed = True
        self._backend = None
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except (ImportError, RuntimeError):
            pass

    def _transcribe_array(self, audio: np.ndarray) -> str:
        if self._backend is None:
            raise ModelUnavailableError("Parakeet engine is not loaded.")
        return self._transcribe_with(self._backend, audio)

    def _transcribe_with(self, backend: Any, audio: np.ndarray) -> str:
        sample_rate = int(backend.preprocessor_config.sample_rate)
        # No zero-padding to fixed lengths: the decoder would step through the
        # padding and it skews feature normalization. Measured faster and more
        # accurate without it, with no slowdown at unwarmed lengths.
        return self.transcribe_impl(
            backend,
            trim_silence(audio, sample_rate, voiced_rms=self.trim_rms_threshold),
            self.beam_size,
        )


TRIM_MARGIN_SECONDS = 0.1


def trim_silence(audio: np.ndarray, sample_rate: int, *, voiced_rms: float | None) -> np.ndarray:
    """Drop leading/trailing silence, keeping a margin; unchanged if nothing is voiced."""

    if voiced_rms is None:
        return audio
    span = voiced_span(audio, sample_rate, voiced_rms=voiced_rms)
    if span is None:
        return audio
    margin = int(sample_rate * TRIM_MARGIN_SECONDS)
    return audio[max(0, span[0] - margin) : min(audio.size, span[1] + margin)]


def build_engine(config: AppConfig) -> TranscriptionEngine:
    model = _cached_model_path(config.selected_model)
    if config.engine == "whisper":
        return Transcriber(
            model=model,
            language=config.language,
            initial_prompt=config.whisper_initial_prompt,
            offline=True,
            temperature=0.0,
        )
    if config.engine == "parakeet":
        return ParakeetEngine(
            model=model,
            offline=True,
            beam_size=config.parakeet_beam_size,
            quantization_bits=config.parakeet_quantization_bits or None,
            trim_rms_threshold=config.silence_rms_threshold * VOICED_FRAME_RMS_FACTOR,
        )
    raise ValueError(f"Unsupported transcription engine: {config.engine}")


def _cached_model_path(model: str) -> str:
    from .model_manager import resolve_cached_model

    snapshot = resolve_cached_model(model)
    return str(snapshot) if snapshot is not None else model


class _ParakeetPreview:
    # Encoder frames of left/right attention context carried between chunks.
    CONTEXT_SIZE = (256, 256)

    def __init__(self, backend: Any) -> None:
        self._stream: Any = backend.transcribe_stream(
            context_size=self.CONTEXT_SIZE,
            keep_original_attention=True,
        )
        self._stream.__enter__()  # a no-op with keep_original_attention=True

    def feed(self, audio: np.ndarray) -> str:
        import mlx.core as mx

        self._stream.add_audio(mx.array(audio.astype(np.float32, copy=False)))
        return str(self._stream.result.text).strip()

    def close(self) -> None:
        # __exit__ would restore attention (unchanged here) and clear MLX's
        # global buffer cache mid-inference; dropping the stream is enough.
        self._stream = None
