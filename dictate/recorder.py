from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import sounddevice as sd


class AudioCaptureError(RuntimeError):
    pass


# Re-initializing PortAudio closes every open stream, so a refresh is skipped
# while any Recorder holds one (for example a kept-open microphone).
_portaudio_lock = threading.Lock()
_open_streams = 0
# A healthy input callback fires every 10-30 ms; a gap this long means the
# kept-open stream died (device removed, sleep/wake) and must be reopened.
PERSISTENT_STREAM_STALE_SECONDS = 1.0
# How often a kept-open stream checks whether macOS switched the default input.
DEFAULT_INPUT_POLL_SECONDS = 2.0


def current_default_input_name() -> str | None:
    """The live macOS default input; PortAudio's view is frozen while a stream is open."""

    try:
        import objc

        objc.loadBundle(
            "AVFoundation",
            {},
            bundle_path="/System/Library/Frameworks/AVFoundation.framework",
        )
        device = objc.lookUpClass("AVCaptureDevice").defaultDeviceWithMediaType_("soun")
    except Exception:  # noqa: BLE001 - PyObjC boundary
        return None
    return str(device.localizedName()) if device is not None else None


def refresh_devices() -> None:
    """Re-scan audio hardware; PortAudio otherwise keeps its launch-time device list.

    About 5 ms, so it runs before each recording to pick up devices such as
    AirPods connected after launch. It is a no-op while a stream is open.
    """

    with _portaudio_lock:
        if _open_streams:
            logging.debug("Skipping audio device refresh while a stream is open.")
            return
        try:
            sd._terminate()
            sd._initialize()
        except Exception:  # noqa: BLE001 - PortAudio boundary
            logging.warning("Could not refresh the audio device list.", exc_info=True)


def _track_stream(delta: int) -> None:
    global _open_streams
    with _portaudio_lock:
        _open_streams = max(0, _open_streams + delta)


def input_device_names() -> list[str]:
    refresh_devices()
    try:
        devices = sd.query_devices()
    except Exception:  # noqa: BLE001 - PortAudio boundary
        logging.warning("Could not list audio input devices.", exc_info=True)
        return []
    return [
        str(device["name"])
        for device in devices  # type: ignore[union-attr]
        if int(device["max_input_channels"]) > 0
    ]


def _input_device_index(name: str) -> int | None:
    for index, device in enumerate(sd.query_devices()):  # type: ignore[arg-type]
        if device["name"] == name and int(device["max_input_channels"]) > 0:
            return index
    return None


@dataclass(frozen=True)
class Recording:
    audio: np.ndarray
    sample_rate: int
    started_at: float
    stopped_at: float

    @property
    def duration_seconds(self) -> float:
        """Seconds of captured audio; a dead device yields zero, not wall time."""

        if self.sample_rate <= 0:
            return 0.0
        return self.audio.size / self.sample_rate

    @property
    def wall_seconds(self) -> float:
        return max(0.0, self.stopped_at - self.started_at)

    @property
    def rms(self) -> float:
        if self.audio.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(self.audio, dtype=np.float64))))


class Recorder:
    """Capture microphone audio into a preallocated buffer.

    With ``persistent=True`` the input stream stays open between recordings and
    the last ``preroll_seconds`` are kept in a ring buffer, so speech that
    begins as the hotkey goes down is not clipped. macOS shows its microphone
    indicator for as long as the stream is open, so this is opt-in.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16_000,
        channels: int = 1,
        max_seconds: int = 120,
        device: str = "",
        persistent: bool = False,
        preroll_seconds: float = 0.3,
        default_input_name: Callable[[], str | None] = current_default_input_name,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if channels <= 0:
            raise ValueError("channels must be positive")
        if max_seconds <= 0:
            raise ValueError("max_seconds must be positive")
        if preroll_seconds < 0:
            raise ValueError("preroll_seconds must be non-negative")

        self.sample_rate = sample_rate
        self.channels = channels
        self.max_seconds = max_seconds
        # Input device name; empty means the current macOS default input.
        self.device = device
        self.persistent = persistent
        self._default_input_name = default_input_name
        self._opened_device_name: str | None = None
        self._device_changed = threading.Event()
        self._watch_stop: threading.Event | None = None
        self._lock = threading.Lock()
        # Set whenever recorded audio arrives (and on stop), so consumers such
        # as VAD auto-stop react to each block instead of polling on a timer.
        self._audio_arrived = threading.Event()
        self._stream: Any | None = None
        self._recording = False
        self._started_at = 0.0
        self._max_samples = sample_rate * max_seconds
        self._buffer = np.empty(self._max_samples, dtype=np.float32)
        self._sample_count = 0
        self._read_offset = 0
        self._last_audio_at = 0.0
        self._level = 0.0
        self._preroll = np.zeros(int(sample_rate * preroll_seconds), dtype=np.float32)
        self._preroll_end = 0
        self._preroll_filled = 0

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    def open(self) -> None:
        """Persistent mode: open the stream ahead of the first recording."""

        with self._lock:
            if self._stream is None:
                self._open_stream_locked()
        self._start_default_input_watch()

    def close(self) -> None:
        """Close the input stream, ending any recording."""

        with self._lock:
            stream = self._stream
            self._stream = None
            self._recording = False
        if self._watch_stop is not None:
            self._watch_stop.set()
            self._watch_stop = None
        _close_stream(stream)

    def start(self) -> None:
        with self._lock:
            if self._recording:
                return
            self._sample_count = 0
            self._read_offset = 0
            self._started_at = time.monotonic()
            stale = self._started_at - self._last_audio_at > PERSISTENT_STREAM_STALE_SECONDS
            switched = self._device_changed.is_set()
            if self._stream is not None and self.persistent and (stale or switched):
                self._device_changed.clear()
                logging.warning(
                    "Kept-open microphone %s; reopening.",
                    "switched to a new default input" if switched else "stopped delivering audio",
                )
                stale, self._stream = self._stream, None
                self._preroll_filled = 0
                _close_stream(stale)
            if self._stream is None:
                self._last_audio_at = self._started_at
                self._open_stream_locked()
            elif self.persistent:
                self._take_preroll_locked()
            self._recording = True

    def stop(self) -> Recording:
        with self._lock:
            self._recording = False
            started_at = self._started_at
            self._audio_arrived.set()  # wake waiters so they notice the stop
            stream = None
            if not self.persistent:
                stream, self._stream = self._stream, None

        stopped_at = time.monotonic()
        _close_stream(stream)

        with self._lock:
            audio = self._buffer[: self._sample_count].copy()
            self._sample_count = 0
            self._read_offset = 0

        return Recording(
            audio=audio.reshape(-1),
            sample_rate=self.sample_rate,
            started_at=started_at,
            stopped_at=stopped_at,
        )

    def _open_stream_locked(self) -> None:
        try:
            # Safe here: no stream is open, so re-initializing PortAudio is harmless.
            refresh_devices()
            device_index = None
            if self.device:
                device_index = _input_device_index(self.device)
                if device_index is None:
                    logging.warning(
                        "Input device %r is not connected; using the default input.",
                        self.device,
                    )
            default = sd.query_devices(kind="input")
            self._opened_device_name = self.device or (
                str(default["name"]) if isinstance(default, dict) else None
            )
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                device=device_index,
                callback=self._callback,
            )
            _track_stream(+1)
            self._stream.start()
        except Exception as exc:
            if self._stream is not None:
                _track_stream(-1)
            self._stream = None
            self._sample_count = 0
            self._read_offset = 0
            raise AudioCaptureError(
                "Could not open the microphone input. Check Microphone "
                "permission, reconnect the device, or choose a valid "
                "default input device in macOS Sound settings."
            ) from exc

    def _start_default_input_watch(self) -> None:
        # A named device does not follow the system default; nothing to watch.
        if not self.persistent or self.device or self._watch_stop is not None:
            return
        stop = threading.Event()
        self._watch_stop = stop
        threading.Thread(
            target=self._watch_default_input,
            args=(stop,),
            name="vox-default-input",
            daemon=True,
        ).start()

    def _watch_default_input(self, stop: threading.Event) -> None:
        while not stop.wait(DEFAULT_INPUT_POLL_SECONDS):
            current = self._default_input_name()
            with self._lock:
                opened = self._opened_device_name
            if current and opened and current != opened:
                self._device_changed.set()

    def _take_preroll_locked(self) -> None:
        size = self._preroll.size
        count = self._preroll_filled
        if count:
            start = (self._preroll_end - count) % size
            indices = (np.arange(count) + start) % size
            self._buffer[:count] = self._preroll[indices]
        self._sample_count = count
        self._preroll_filled = 0

    def snapshot(self) -> Recording:
        """Copy the recording so far.

        VAD polling should use :meth:`read_new_audio` to avoid repeatedly copying
        and processing the complete recording.
        """

        with self._lock:
            audio = self._buffer[: self._sample_count].copy()
            started_at = self._started_at
        return Recording(
            audio=audio.reshape(-1),
            sample_rate=self.sample_rate,
            started_at=started_at,
            stopped_at=time.monotonic(),
        )

    def seconds_since_audio(self) -> float:
        """Time since the input callback last delivered samples (or since start)."""

        with self._lock:
            last = self._last_audio_at
        return max(0.0, time.monotonic() - last)

    def level(self) -> float:
        """RMS of the most recent input callback, for the level meter."""

        with self._lock:
            return self._level if self._recording else 0.0

    def audio_since(self, offset: int) -> tuple[np.ndarray, int]:
        """Samples recorded after ``offset``, without moving the VAD read cursor."""

        with self._lock:
            end = self._sample_count
            audio = self._buffer[min(offset, end) : end].copy()
        return audio, end

    def wait_for_audio(self, timeout: float) -> bool:
        """Block until new recorded audio (or a stop) arrives; False on timeout."""

        arrived = self._audio_arrived.wait(timeout)
        self._audio_arrived.clear()
        return arrived

    def interrupt_wait(self) -> None:
        """Wake any wait_for_audio() caller without new audio."""

        self._audio_arrived.set()

    def read_new_audio(self) -> np.ndarray:
        """Return only samples captured since the previous read.

        The returned array owns its memory, so the audio callback can immediately
        continue writing into the fixed recording buffer.
        """

        with self._lock:
            start = self._read_offset
            stop = self._sample_count
            audio = self._buffer[start:stop].copy()
            self._read_offset = stop
        return audio

    def _callback(
        self,
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        del frames, time_info
        if status:
            logging.warning("Audio capture warning: %s", status)

        chunk = np.asarray(indata[:, 0], dtype=np.float32)
        level = float(np.sqrt(np.mean(np.square(chunk)))) if chunk.size else 0.0
        with self._lock:
            self._last_audio_at = time.monotonic()
            self._level = level
            if not self._recording:
                self._write_preroll_locked(chunk)
                return
            remaining = self._max_samples - self._sample_count
            if remaining <= 0:
                if self.persistent:
                    return  # keep the shared stream alive; the max timer stops us
                raise sd.CallbackStop
            write_count = min(chunk.size, remaining)
            write_end = self._sample_count + write_count
            self._buffer[self._sample_count : write_end] = chunk[:write_count]
            self._sample_count = write_end
            self._audio_arrived.set()
            if write_count < chunk.size and not self.persistent:
                raise sd.CallbackStop

    def _write_preroll_locked(self, chunk: np.ndarray) -> None:
        size = self._preroll.size
        if size == 0:
            return
        if chunk.size >= size:
            self._preroll[:] = chunk[-size:]
            self._preroll_end = 0
            self._preroll_filled = size
            return
        end = self._preroll_end + chunk.size
        if end <= size:
            self._preroll[self._preroll_end : end] = chunk
        else:
            split = size - self._preroll_end
            self._preroll[self._preroll_end :] = chunk[:split]
            self._preroll[: end - size] = chunk[split:]
        self._preroll_end = end % size
        self._preroll_filled = min(size, self._preroll_filled + chunk.size)


def _close_stream(stream: Any | None) -> None:
    if stream is None:
        return
    _track_stream(-1)
    try:
        # PortAudio's graceful stop waits for pending callbacks. That can leave a
        # menu-bar app looking frozen when a device disappears or a callback
        # stalls. Captured input is already in our own buffer, so aborting is
        # both lossless for Vox Terminal and bounded.
        stream.abort()
    except Exception as exc:  # noqa: BLE001 - PortAudio boundary
        logging.warning("Could not abort audio input: %s", exc)
    try:
        stream.close()
    except Exception as exc:  # noqa: BLE001 - PortAudio boundary
        logging.warning("Could not close audio input: %s", exc)
