from __future__ import annotations

import logging
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .network import install_runtime_network_policy

# This must run before importing engine and Hugging Face-adjacent modules.
install_runtime_network_policy()

from .config import (  # noqa: E402
    AppConfig,
    AppProfile,
    requires_engine_reload,
    split_key_actions,
)
from .continuity import Insertion, spaced, undo_count  # noqa: E402
from .doctor import permission_target_description  # noqa: E402
from .engines import TranscriptionEngine, build_engine  # noqa: E402
from .history import TranscriptHistory  # noqa: E402
from .hotkey import HotkeyCallbacks, HotkeyListener, hotkey_title  # noqa: E402
from .injector import (  # noqa: E402
    ClipboardInjector,
    FrontmostApp,
    InjectionError,
    TextInjector,
    accessibility_trusted,
    build_injector,
    delete_backward,
    frontmost_app,
)
from .latency import LatencyHistory, LatencySample  # noqa: E402
from .postprocess import (  # noqa: E402
    VOICED_FRAME_RMS_FACTOR,
    TranscriptPostprocessor,
    voiced_seconds,
)
from .recorder import AudioCaptureError, Recorder, Recording  # noqa: E402
from .status import ServiceStatus  # noqa: E402
from .transcriber import ModelUnavailableError  # noqa: E402
from .vad import StreamingEnergyVad  # noqa: E402

START_SOUND = "/System/Library/Sounds/Tink.aiff"
STOP_SOUND = "/System/Library/Sounds/Pop.aiff"
# A healthy input callback fires every ~10-30 ms; this long a gap means the device died.
AUDIO_STALL_SECONDS = 2.0
# In hybrid mode a press shorter than this latches recording on (tap); a longer
# hold behaves like push-to-talk and stops on release.
HYBRID_TAP_SECONDS = 0.3
# Shortest gap between VAD passes when the recorder signals every audio block.
VAD_MIN_INTERVAL_SECONDS = 0.05
# Live preview cadence, and the audio length after which it stops updating:
# each streaming step re-reads a growing context, so cost rises with length.
PREVIEW_INTERVAL_SECONDS = 0.5
PREVIEW_MAX_SECONDS = 30.0
PreviewCallback = Callable[[str | None], None]
StatusCallback = Callable[[str], None]


@dataclass(frozen=True)
class _TranscriptionJob:
    recording: Recording
    release_started_ns: int
    finalized_ns: int


class DictateService:
    def __init__(
        self,
        config: AppConfig,
        *,
        status_callback: StatusCallback | None = None,
        recorder: Recorder | None = None,
        transcriber: TranscriptionEngine | None = None,
        injector: TextInjector | None = None,
        history: TranscriptHistory | None = None,
        vad_auto_stop: StreamingEnergyVad | None = None,
        latency_history: LatencyHistory | None = None,
        postprocessor: TranscriptPostprocessor | None = None,
    ) -> None:
        self.config = config
        self.recorder = recorder or self._build_recorder(config)
        self.transcriber = transcriber or build_engine(config)
        self.injector = injector or build_injector(
            paste_mode=config.paste_mode,
            restore_clipboard=config.restore_clipboard,
            restore_delay_seconds=config.clipboard_restore_delay_ms / 1000,
        )
        self.history = history or TranscriptHistory(config.history_size)
        self.latency_history = latency_history or LatencyHistory()
        self.postprocessor = postprocessor or TranscriptPostprocessor(
            replacement_rules=config.replacement_rules,
            voice_macros=config.voice_macros,
            voice_commands_enabled=config.voice_commands_enabled,
            inline_commands=config.inline_voice_commands,
        )
        self.vad_auto_stop = vad_auto_stop or StreamingEnergyVad(
            silence_seconds=config.vad_silence_seconds,
            min_speech_seconds=config.vad_min_speech_seconds,
            speech_rms_threshold=config.silence_rms_threshold,
        )
        self._status_callback = status_callback
        self._status = ServiceStatus.STOPPED
        # Serializes status transitions coming from hotkey, VAD, timer, and worker threads.
        self._state_lock = threading.RLock()
        self._recording_lock = threading.Lock()
        self._recording_generation = 0
        self._press_started_at: float | None = None
        # Held while one transcription job runs; stop() waits on it before closing the model.
        self._transcribing = threading.Lock()
        self._jobs: queue.SimpleQueue[_TranscriptionJob | None] = queue.SimpleQueue()
        self._queued_jobs = 0
        # True while start() loads the model; recordings are accepted meanwhile.
        self._loading = False
        self._worker: threading.Thread | None = None
        self._shutdown = threading.Event()
        self._listener: HotkeyListener | None = None
        self._max_timer: threading.Timer | None = None
        self._vad_lock = threading.Lock()
        self._vad_stop_event: threading.Event | None = None
        self._vad_thread: threading.Thread | None = None
        self._preview_stop: threading.Event | None = None
        self._preview_thread: threading.Thread | None = None
        self._preview_callback: PreviewCallback | None = None
        self._notice_callback: Callable[[str], None] | None = None
        self._sounds: dict[str, Any] = {}
        # What the last dictation inserted and where, for spacing and undo.
        self._last_insertion: Insertion | None = None
        # One lookup per job gives both the paste target and its app profile.
        self._frontmost_app: Callable[[], FrontmostApp | None] = frontmost_app
        # Per-app profile caches, rebuilt lazily and cleared on reconfigure.
        self._profile_postprocessors: dict[str, TranscriptPostprocessor] = {}
        self._injectors_by_mode: dict[str, TextInjector] = {}
        self._delete_backward: Callable[[int], None] = delete_backward
        self.last_error: str | None = None

    @property
    def status(self) -> str:
        return self._status

    def set_preview_callback(self, callback: PreviewCallback | None) -> None:
        """Receive live preview text while recording; None means hide it."""

        self._preview_callback = callback

    def set_notice_callback(self, callback: Callable[[str], None] | None) -> None:
        """Receive short informational messages that are not errors."""

        self._notice_callback = callback

    def _notice(self, message: str) -> None:
        callback = self._notice_callback
        if callback is None:
            return
        try:
            callback(message)
        except Exception:
            logging.exception("Notice callback failed.")

    def input_level(self) -> float:
        level = getattr(self.recorder, "level", None)
        return float(level()) if level is not None else 0.0

    def set_status_callback(self, callback: StatusCallback | None) -> None:
        self._status_callback = callback
        if callback is not None:
            callback(self._status)

    def start(self) -> bool:
        self.last_error = None
        self._loading = True
        self._set_status(ServiceStatus.LOADING)
        # Listen before loading the model: dictation can start right away, and
        # recordings queue behind the model lock until the model is ready.
        try:
            self._listener = self._start_hotkey_listener(self.config.hotkey)
        except Exception as exc:
            logging.exception("Could not start global hotkey listener: %s", exc)
            self.last_error = f"Could not start the global hotkey: {exc}"
            self._set_status(ServiceStatus.ERROR)
            return False
        self._open_persistent_microphone()

        with self._transcribing:
            try:
                logging.info(
                    "Loading %s model once at startup: %s",
                    self.config.engine,
                    self.config.selected_model,
                )
                self.transcriber.load()
            except ModelUnavailableError as exc:
                logging.error("%s", exc)
                self.last_error = str(exc)
                self._set_status(ServiceStatus.ERROR)
                return False
            except Exception as exc:
                logging.exception("Model startup failed: %s", exc)
                self.last_error = f"Model startup failed: {exc}"
                self._set_status(ServiceStatus.ERROR)
                return False
            finally:
                self._loading = False

        self._settle_status()
        logging.info("Vox Terminal is ready. Hotkey mode: %s.", self.config.mode)
        return True

    def run_forever(self) -> int:
        self._install_signal_handlers()
        if not self.start():
            return 1
        try:
            while not self._shutdown.is_set():
                _run_main_loop_for(0.25)
        except KeyboardInterrupt:
            self._shutdown.set()
        finally:
            self.stop()
        return 0

    def stop(self) -> None:
        self._shutdown.set()
        self._cancel_max_timer()
        self._stop_vad_monitor()
        self._join_preview(self._detach_preview())
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception as exc:  # noqa: BLE001 - cleanup must not abort shutdown
                logging.warning("Could not stop hotkey listener: %s", exc)
            self._listener = None
        with self._recording_lock:
            if self.recorder.is_recording:
                try:
                    self.recorder.stop()
                except Exception as exc:  # noqa: BLE001 - cleanup must not abort shutdown
                    logging.warning("Could not stop active recording: %s", exc)
            close = getattr(self.recorder, "close", None)
            if close is not None:
                try:
                    close()
                except Exception as exc:  # noqa: BLE001 - cleanup must not abort shutdown
                    logging.warning("Could not close audio input: %s", exc)
        # Wake the worker so it exits; queued jobs are dropped after shutdown.
        self._jobs.put(None)
        with self._transcribing:
            close = getattr(self.transcriber, "close", None)
            if close is not None:
                try:
                    close()
                except Exception as exc:  # noqa: BLE001 - cleanup must not abort shutdown
                    logging.warning("Could not close transcription engine: %s", exc)
        # The next service instance reloads this file, so pending timings land first.
        if not self.latency_history.flush():
            logging.warning("Timed out saving latency data during shutdown.")
        self._set_status(ServiceStatus.STOPPED)

    def _start_hotkey_listener(self, hotkey: str) -> HotkeyListener:
        listener = HotkeyListener(
            HotkeyCallbacks(
                on_press=self._on_hotkey_press,
                on_release=self._on_hotkey_release,
                on_no_events=self._warn_input_monitoring,
                on_cancel=self._cancel_recording,
                should_swallow_escape=lambda: self.recorder.is_recording,
            ),
            hotkey=hotkey,
            can_intercept=accessibility_trusted,
            dispatch_in_thread=True,
        )
        listener.start()
        return listener

    def _swap_hotkey_listener(self, hotkey: str) -> None:
        old = self._listener
        if old is None:
            return  # not started yet; start() will use the new key
        # Start the new listener first: if it fails, the old key keeps working
        # and the caller falls back to a full restart.
        self._listener = self._start_hotkey_listener(hotkey)
        try:
            old.stop()
        except Exception as exc:  # noqa: BLE001 - the new listener is already live
            logging.warning("Could not stop the previous hotkey listener: %s", exc)
        logging.info("Hotkey changed to %s without reloading the model.", hotkey_title(hotkey))

    def reconfigure(self, config: AppConfig) -> None:
        """Apply settings that do not need a model reload to the running service."""

        if requires_engine_reload(self.config, config):
            raise ValueError("Engine settings changed; restart the service instead.")
        if config.hotkey != self.config.hotkey:
            # Outside the recording lock: stopping the old listener waits for its
            # dispatch thread, which may itself need that lock.
            self._swap_hotkey_listener(config.hotkey)
        with self._recording_lock:
            old = self.config
            self.config = config
            if old.silence_rms_threshold != config.silence_rms_threshold and hasattr(
                self.transcriber, "trim_rms_threshold"
            ):
                self.transcriber.trim_rms_threshold = (  # type: ignore[attr-defined]
                    config.silence_rms_threshold * VOICED_FRAME_RMS_FACTOR
                )
            if (old.language, old.whisper_initial_prompt) != (
                config.language,
                config.whisper_initial_prompt,
            ):
                # Whisper reads these per call; Parakeet has neither.
                if hasattr(self.transcriber, "language"):
                    self.transcriber.language = config.language  # type: ignore[attr-defined]
                if hasattr(self.transcriber, "initial_prompt"):
                    self.transcriber.initial_prompt = config.whisper_initial_prompt  # type: ignore[attr-defined]
            if (old.paste_mode, old.restore_clipboard, old.clipboard_restore_delay_ms) != (
                config.paste_mode,
                config.restore_clipboard,
                config.clipboard_restore_delay_ms,
            ):
                self.injector = build_injector(
                    paste_mode=config.paste_mode,
                    restore_clipboard=config.restore_clipboard,
                    restore_delay_seconds=config.clipboard_restore_delay_ms / 1000,
                )
            if (
                old.replacement_rules,
                old.voice_macros,
                old.voice_commands_enabled,
                old.inline_voice_commands,
            ) != (
                config.replacement_rules,
                config.voice_macros,
                config.voice_commands_enabled,
                config.inline_voice_commands,
            ):
                self.postprocessor = TranscriptPostprocessor(
                    replacement_rules=config.replacement_rules,
                    voice_macros=config.voice_macros,
                    voice_commands_enabled=config.voice_commands_enabled,
                    inline_commands=config.inline_voice_commands,
                )
            if (
                old.vad_silence_seconds,
                old.vad_min_speech_seconds,
                old.silence_rms_threshold,
            ) != (
                config.vad_silence_seconds,
                config.vad_min_speech_seconds,
                config.silence_rms_threshold,
            ):
                with self._vad_lock:
                    self.vad_auto_stop = StreamingEnergyVad(
                        silence_seconds=config.vad_silence_seconds,
                        min_speech_seconds=config.vad_min_speech_seconds,
                        speech_rms_threshold=config.silence_rms_threshold,
                    )
            recorder_changed = (
                old.max_recording_seconds,
                old.input_device,
                old.keep_microphone_open,
            ) != (
                config.max_recording_seconds,
                config.input_device,
                config.keep_microphone_open,
            )
            if recorder_changed and not self.recorder.is_recording:
                close = getattr(self.recorder, "close", None)
                if close is not None:
                    close()
                self.recorder = self._build_recorder(config)
                self._open_persistent_microphone()
            # Profiles, rules, or paste settings may have changed: rebuild lazily.
            self._profile_postprocessors.clear()
            self._injectors_by_mode.clear()
        logging.info("Applied settings without reloading the model.")

    def undo_last_insertion(self) -> bool:
        """Remove the previous dictation with Backspace when that is provably safe."""

        app = self._frontmost_app()
        pid = app.pid if app is not None else None
        count, reason = undo_count(self._last_insertion, pid, time.monotonic())
        if count is None:
            # A safety refusal, not a failure: tell the user without an error state.
            logging.info("Undo refused: %s", reason)
            self._notice(f"Nothing undone: {reason}")
            return False
        try:
            self._delete_backward(count)
        except InjectionError as exc:
            logging.error("%s", exc)
            self.last_error = str(exc)
            self._set_status(ServiceStatus.ERROR)
            return False
        self._last_insertion = None
        logging.info("Removed the last dictation (%d characters).", count)
        return True

    @staticmethod
    def _build_recorder(config: AppConfig) -> Recorder:
        return Recorder(
            max_seconds=config.max_recording_seconds,
            device=config.input_device,
            persistent=config.keep_microphone_open,
        )

    def _open_persistent_microphone(self) -> None:
        if not self.config.keep_microphone_open:
            return
        open_stream = getattr(self.recorder, "open", None)
        if open_stream is None:
            return
        try:
            open_stream()
        except AudioCaptureError as exc:
            # Not fatal: the first recording retries opening the stream.
            logging.warning("Could not keep the microphone open: %s", exc)

    def paste_text(self, text: str) -> None:
        """Paste an earlier transcript again through the configured injector."""

        try:
            self.injector.inject(text)
        except InjectionError as exc:
            logging.error("%s", exc)
            self.last_error = str(exc)
            self._set_status(ServiceStatus.ERROR)

    def history_text(self) -> str:
        return self.history.render()

    def clear_history(self) -> None:
        self.history.clear()

    def performance_text(self) -> str:
        return self.latency_history.render()

    def clear_performance_data(self) -> None:
        self.latency_history.clear()

    def _install_signal_handlers(self) -> None:
        def handle_signal(signum: int, frame: object) -> None:
            del signum, frame
            self._shutdown.set()

        signal.signal(signal.SIGINT, handle_signal)
        signal.signal(signal.SIGTERM, handle_signal)

    def _on_hotkey_press(self, at: float | None = None) -> None:
        if self.config.mode in {"toggle", "hybrid"} and self.recorder.is_recording:
            self._press_started_at = None
            self._finish_recording("toggle stop")
            return
        self._press_started_at = time.monotonic() if at is None else at
        self._begin_recording()

    def _on_hotkey_release(self, at: float | None = None) -> None:
        if self.config.mode == "hold":
            self._finish_recording("hotkey release")
            return
        if self.config.mode != "hybrid" or self._press_started_at is None:
            return
        # Key-event times, not handling times: opening the microphone on press
        # must not turn a quick tap into a hold.
        held = (time.monotonic() if at is None else at) - self._press_started_at
        self._press_started_at = None
        if held >= HYBRID_TAP_SECONDS:
            self._finish_recording("hotkey release")
            return
        # A tap latches recording on; the next press or trailing silence stops it.
        with self._recording_lock:
            if self.recorder.is_recording:
                self._start_vad_monitor(self._recording_generation, latched=True)

    def _cancel_recording(self) -> None:
        """Esc: stop and discard the current recording without transcribing it."""

        with self._recording_lock:
            if not self.recorder.is_recording:
                return
            try:
                self.recorder.stop()
            except Exception:
                logging.exception("Could not stop cancelled recording.")
            finally:
                self._cancel_max_timer()
                vad_thread = self._detach_vad_monitor()
                preview_thread = self._detach_preview()
        self._join_vad_monitor(vad_thread)
        self._join_preview(preview_thread)
        self._press_started_at = None
        logging.info("Recording cancelled.")
        self._settle_status()

    def _begin_recording(self) -> None:
        if self._shutdown.is_set():
            return
        with self._recording_lock:
            if self.recorder.is_recording:
                return
            # Start the cue before the microphone opens so its attack is not captured.
            self._play_sound(START_SOUND)
            try:
                with self._vad_lock:
                    self.vad_auto_stop.reset()
                self.recorder.start()
            except AudioCaptureError as exc:
                logging.error("%s", exc)
                self.last_error = str(exc)
                self._set_status(ServiceStatus.ERROR)
                return
            except Exception as exc:
                logging.exception("Could not start recording: %s", exc)
                self.last_error = f"Could not start recording: {exc}"
                self._set_status(ServiceStatus.ERROR)
                return
            self._recording_generation += 1
            generation = self._recording_generation
            self._start_max_timer(generation)
            self._start_vad_monitor(generation)
            self._start_preview()
            self._set_status(ServiceStatus.RECORDING)

        if self._queued_jobs or self._transcribing.locked():
            logging.info("Recording while an earlier transcription is in flight.")
        logging.info("Recording...")

    def _finish_recording(self, reason: str, generation: int | None = None) -> None:
        release_started_ns = time.perf_counter_ns()
        recording: Recording | None = None
        with self._recording_lock:
            if not self.recorder.is_recording:
                return
            if generation is not None and generation != self._recording_generation:
                # A timer or VAD decision from an earlier recording arrived late.
                return
            try:
                recording = self.recorder.stop()
            except Exception as exc:
                logging.exception("Could not stop recording: %s", exc)
                self.last_error = f"Could not stop recording: {exc}"
                self._set_status(ServiceStatus.ERROR)
            finally:
                self._cancel_max_timer()
                vad_thread = self._detach_vad_monitor()
                preview_thread = self._detach_preview()
        # Join outside the lock: the VAD thread may itself be waiting for it.
        self._join_vad_monitor(vad_thread)
        # Never wait for the preview here: it exits on its own, and the final
        # pass takes the model lock after any preview step still in flight.
        del preview_thread
        self._emit_preview(None)
        if recording is None:
            return

        finalized_ns = time.perf_counter_ns()

        self._play_sound(STOP_SOUND)
        logging.info("Stopped recording: %s.", reason)

        minimum = self.config.min_recording_ms / 1000.0
        if recording.duration_seconds < minimum:
            logging.info("Ignoring %.0f ms recording.", recording.duration_seconds * 1000)
            self._settle_status()
            return

        self._enqueue(_TranscriptionJob(recording, release_started_ns, finalized_ns))

    def _enqueue(self, job: _TranscriptionJob) -> None:
        if self._shutdown.is_set():
            logging.info("Dropping recording finished after shutdown.")
            return
        with self._state_lock:
            if not self.recorder.is_recording:
                self._set_status(ServiceStatus.TRANSCRIBING)
            self._queued_jobs += 1
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._worker_loop,
                    name="vox-transcription",
                    daemon=True,
                )
                self._worker.start()
        self._jobs.put(job)

    def _worker_loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            with self._state_lock:
                self._queued_jobs -= 1
            if self._shutdown.is_set():
                logging.info("Dropping queued recording after shutdown.")
                continue
            self._transcribe_and_inject(
                job.recording,
                job.release_started_ns,
                job.finalized_ns,
            )

    def _start_max_timer(self, generation: int | None = None) -> None:
        self._cancel_max_timer()
        self._max_timer = threading.Timer(
            self.config.max_recording_seconds,
            self._on_max_recording_time,
            args=(generation,),
        )
        self._max_timer.daemon = True
        self._max_timer.start()

    def _cancel_max_timer(self) -> None:
        if self._max_timer is not None:
            self._max_timer.cancel()
            self._max_timer = None

    def _on_max_recording_time(self, generation: int | None = None) -> None:
        logging.info("Recording reached %ss cap.", self.config.max_recording_seconds)
        self._finish_recording("maximum duration", generation)

    def _start_vad_monitor(self, generation: int | None = None, *, latched: bool = False) -> None:
        self._stop_vad_monitor()
        if not self.config.vad_auto_stop:
            return
        # Hold mode stops on release; hybrid only auto-stops once a tap latched it.
        if self.config.mode == "hold" or (self.config.mode == "hybrid" and not latched):
            return
        # A fresh event per recording: a late thread can never be revived.
        stop_event = threading.Event()
        self._vad_stop_event = stop_event
        self._vad_thread = threading.Thread(
            target=self._vad_monitor_loop,
            args=(stop_event, generation),
            daemon=True,
        )
        self._vad_thread.start()

    def _detach_vad_monitor(self) -> threading.Thread | None:
        if self._vad_stop_event is not None:
            self._vad_stop_event.set()
            interrupt = getattr(self.recorder, "interrupt_wait", None)
            if interrupt is not None:
                interrupt()  # the monitor may be blocked waiting for audio
        thread = self._vad_thread
        self._vad_stop_event = None
        self._vad_thread = None
        return thread

    def _join_vad_monitor(self, thread: threading.Thread | None) -> None:
        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=1.0)

    def _stop_vad_monitor(self) -> None:
        self._join_vad_monitor(self._detach_vad_monitor())

    def _vad_monitor_loop(
        self,
        stop_event: threading.Event,
        generation: int | None = None,
    ) -> None:
        logging.info("VAD auto-stop monitor started.")
        # Recorders that signal new audio wake this loop per audio block, so the
        # stop fires as soon as the silence is long enough; the poll interval
        # remains the upper bound between checks.
        wait_for_audio = getattr(self.recorder, "wait_for_audio", None)
        poll = self.config.vad_poll_seconds
        # Audio blocks can arrive every few ms; batching them keeps the VAD
        # thread off the recorder lock the realtime audio callback also takes.
        min_interval = min(VAD_MIN_INTERVAL_SECONDS, poll)
        last_pass = 0.0
        while True:
            if wait_for_audio is None:
                if stop_event.wait(poll):
                    return
            else:
                wait_for_audio(poll)
                remaining = min_interval - (time.monotonic() - last_pass)
                if (remaining > 0 and stop_event.wait(remaining)) or stop_event.is_set():
                    return
            last_pass = time.monotonic()
            if self._audio_input_stalled():
                logging.warning(
                    "No audio from the input device for %.0fs; stopping recording.",
                    AUDIO_STALL_SECONDS,
                )
                self.last_error = (
                    "The microphone stopped delivering audio. Reconnect it or choose "
                    "another input device in macOS Sound settings."
                )
                self._finish_recording("audio input stopped", generation)
                return
            with self._vad_lock:
                if stop_event.is_set() or not self.recorder.is_recording:
                    return
                try:
                    new_audio = self.recorder.read_new_audio()
                    decision = self.vad_auto_stop.process(
                        new_audio,
                        sample_rate=self.recorder.sample_rate,
                    )
                except Exception as exc:  # noqa: BLE001 - VAD must never end the recording
                    logging.warning("VAD auto-stop failed; continuing recording: %s", exc)
                    return
            if decision.should_stop:
                logging.info(
                    "VAD auto-stop after %.2fs trailing silence.",
                    decision.trailing_silence_seconds,
                )
                self._finish_recording("VAD auto-stop", generation)
                return

    def _start_preview(self) -> None:
        if not self.config.live_preview or not hasattr(self.transcriber, "open_preview"):
            return
        stop_event = threading.Event()
        self._preview_stop = stop_event
        self._preview_thread = threading.Thread(
            target=self._preview_loop,
            args=(stop_event,),
            name="vox-preview",
            daemon=True,
        )
        self._preview_thread.start()

    def _detach_preview(self) -> threading.Thread | None:
        if self._preview_stop is not None:
            self._preview_stop.set()
        thread = self._preview_thread
        self._preview_stop = None
        self._preview_thread = None
        return thread

    def _join_preview(self, thread: threading.Thread | None) -> None:
        if thread is None:
            return
        if thread.is_alive() and threading.current_thread() is not thread:
            thread.join(timeout=2.0)
        self._emit_preview(None)

    def _preview_loop(self, stop_event: threading.Event) -> None:
        stream = None
        offset = 0
        limit = int(PREVIEW_MAX_SECONDS * getattr(self.recorder, "sample_rate", 16_000))
        try:
            while not stop_event.wait(PREVIEW_INTERVAL_SECONDS):
                if offset >= limit:
                    continue
                chunk, end = self.recorder.audio_since(offset)
                if chunk.size == 0:
                    continue
                # Never run MLX alongside a final transcription; retry next tick.
                if not self._transcribing.acquire(blocking=False):
                    continue
                if stop_event.is_set():
                    # Released while waiting for the lock: leave it to the final pass.
                    self._transcribing.release()
                    break
                try:
                    if stream is None:
                        stream = self.transcriber.open_preview()  # type: ignore[attr-defined]
                    text = stream.feed(chunk[: max(0, limit - offset)])
                finally:
                    self._transcribing.release()
                offset = end
                if not stop_event.is_set() and text:
                    self._emit_preview(text)
        except Exception:  # noqa: BLE001 - preview is best-effort; dictation continues
            logging.warning("Live preview stopped after an error.", exc_info=True)
        finally:
            if stream is not None:
                # Lock-free: closing only drops buffers and never touches the model.
                stream.close()
            if self._preview_stop is None:
                # Hide any text that raced past release, unless a newer
                # recording's preview already owns the panel.
                self._emit_preview(None)

    def _emit_preview(self, text: str | None) -> None:
        callback = self._preview_callback
        if callback is None:
            return
        try:
            callback(text)
        except Exception:
            logging.exception("Preview callback failed.")

    def _audio_input_stalled(self) -> bool:
        seconds_since_audio = getattr(self.recorder, "seconds_since_audio", None)
        if seconds_since_audio is None:
            return False
        return seconds_since_audio() > AUDIO_STALL_SECONDS

    def _transcribe_and_inject(
        self,
        recording: Recording,
        release_started_ns: int | None = None,
        finalized_ns: int | None = None,
    ) -> None:
        release_started_ns = release_started_ns or time.perf_counter_ns()
        finalized_ns = finalized_ns or release_started_ns
        sample: LatencySample | None = None
        with self._transcribing:
            if self._shutdown.is_set():
                # The engine may already be closed; never reload it from a stale job.
                logging.info("Dropping recording after shutdown.")
                return
            with self._state_lock:
                if self._status != ServiceStatus.TRANSCRIBING and not self.recorder.is_recording:
                    self._set_status(ServiceStatus.TRANSCRIBING)
            try:
                sample = self._run_job(recording, release_started_ns, finalized_ns)
            except InjectionError as exc:
                logging.error("%s", exc)
                self.last_error = str(exc)
                self._set_status(ServiceStatus.ERROR)
            except Exception as exc:
                logging.exception("Transcription failed: %s", exc)
                self.last_error = f"Transcription failed: {exc}"
                self._set_status(ServiceStatus.ERROR)
            finally:
                self._settle_status()
        if sample is not None:
            # Production histories write in the background, so a queued
            # recording is never held up by the fsync of the timing file.
            self.latency_history.add(sample)

    def _run_job(
        self,
        recording: Recording,
        release_started_ns: int,
        finalized_ns: int,
    ) -> LatencySample | None:
        threshold = self.config.silence_rms_threshold
        rms = recording.rms
        speech_detected = (
            voiced_seconds(recording.audio, recording.sample_rate, silence_rms_threshold=threshold)
            >= self.config.vad_min_speech_seconds
        )
        if rms <= threshold and not speech_detected:
            # The postprocessor discards any transcript of such audio, so skip
            # the model entirely for accidental and silent presses.
            logging.info("No speech detected; skipped transcription.")
            return None
        logging.info("Transcribing %.2fs of audio...", recording.duration_seconds)
        inference_started_ns = time.perf_counter_ns()
        transcript = self.transcriber.transcribe(recording.audio)
        inference_finished_ns = time.perf_counter_ns()
        app = self._frontmost_app()
        profile = self.config.profile_for(app.bundle_id if app is not None else None)
        postprocessor = self._postprocessor_for(profile)
        if postprocessor.undo_requested(transcript):
            self.undo_last_insertion()
            return None
        cleaned = postprocessor.process(
            transcript,
            rms=rms,
            silence_rms_threshold=self.config.silence_rms_threshold,
            speech_detected=speech_detected,
        )
        if not cleaned:
            logging.info("No speech detected; nothing pasted.")
            return None
        postprocess_finished_ns = time.perf_counter_ns()
        text, keys = split_key_actions(cleaned)
        # Record first so a failed paste never loses the transcript.
        if text:
            self.history.add(text)
        pid = app.pid if app is not None else None
        inserted = self._spaced_for(profile, text, pid)
        injector = self._injector_for(profile)
        # The clipboard injector reuses this job's app lookup instead of its own.
        hint = (
            {"slow_app": app.slow_to_paste}
            if app is not None and isinstance(injector, ClipboardInjector)
            else {}
        )
        if inserted:
            injector.inject(inserted, **hint)
        if keys:
            press = getattr(injector, "press_keys", None)
            if press is None:
                logging.warning("This paste mode cannot press keys; skipped %s.", keys)
            else:
                press(keys, **hint)
        # A pressed Return may already have sent the text: never offer to undo it.
        self._last_insertion = (
            Insertion(inserted, pid, time.monotonic()) if inserted and not keys else None
        )
        paste_finished_ns = time.perf_counter_ns()
        sample = LatencySample(
            engine=getattr(self.transcriber, "name", self.config.engine),
            audio_ms=recording.duration_seconds * 1_000,
            finalize_ms=(finalized_ns - release_started_ns) / 1_000_000,
            inference_ms=(inference_finished_ns - inference_started_ns) / 1_000_000,
            postprocess_ms=(postprocess_finished_ns - inference_finished_ns) / 1_000_000,
            paste_ms=(paste_finished_ns - postprocess_finished_ns) / 1_000_000,
            total_ms=(paste_finished_ns - release_started_ns) / 1_000_000,
            queue_ms=max(0.0, (inference_started_ns - finalized_ns) / 1_000_000),
        )
        logging.info(
            "Latency engine=%s audio_ms=%.0f finalize_ms=%.1f queue_ms=%.1f inference_ms=%.1f "
            "postprocess_ms=%.1f paste_ms=%.1f total_ms=%.1f",
            sample.engine,
            sample.audio_ms,
            sample.finalize_ms,
            sample.queue_ms,
            sample.inference_ms,
            sample.postprocess_ms,
            sample.paste_ms,
            sample.total_ms,
        )
        logging.info("Pasted transcript (%d chars).", len(cleaned))
        return sample

    def _postprocessor_for(self, profile: AppProfile | None) -> TranscriptPostprocessor:
        if profile is None or (
            not profile.replacement_rules and profile.inline_voice_commands is None
        ):
            return self.postprocessor
        cached = self._profile_postprocessors.get(profile.bundle_id)
        if cached is None:
            inline = profile.inline_voice_commands
            cached = TranscriptPostprocessor(
                # Later rules win in the matcher, so the app's rules override.
                replacement_rules=self.config.replacement_rules + profile.replacement_rules,
                voice_macros=self.config.voice_macros,
                voice_commands_enabled=self.config.voice_commands_enabled,
                inline_commands=self.config.inline_voice_commands if inline is None else inline,
            )
            self._profile_postprocessors[profile.bundle_id] = cached
        return cached

    def _injector_for(self, profile: AppProfile | None) -> TextInjector:
        mode = profile.paste_mode if profile is not None else None
        if mode is None or mode == self.config.paste_mode:
            return self.injector
        # One injector per mode, shared by every app using it, so two clipboard
        # injectors never race over restoring the same clipboard.
        injector = self._injectors_by_mode.get(mode)
        if injector is None:
            injector = build_injector(
                paste_mode=mode,
                restore_clipboard=self.config.restore_clipboard,
                restore_delay_seconds=self.config.clipboard_restore_delay_ms / 1000,
            )
            self._injectors_by_mode[mode] = injector
        return injector

    def _spaced_for(self, profile: AppProfile | None, text: str, pid: int | None) -> str:
        if not text:
            return ""
        leading = profile.add_leading_space if profile is not None else None
        if leading is False:
            return text
        if leading is True:
            return text if text[:1].isspace() else " " + text
        return spaced(text, self._last_insertion, pid, time.monotonic())

    def _settle_status(self) -> None:
        """Return to idle once no recording or queued transcription remains."""

        with self._state_lock:
            if self._status in {ServiceStatus.ERROR, ServiceStatus.STOPPED}:
                return
            if self.recorder.is_recording:
                return
            if self._queued_jobs > 0:
                self._set_status(ServiceStatus.TRANSCRIBING)
                return
            self._set_status(ServiceStatus.LOADING if self._loading else ServiceStatus.IDLE)

    def _load_sound(self, sound_path: str) -> Any:
        sound = self._sounds.get(sound_path)
        if sound is None:
            from AppKit import NSSound

            sound = NSSound.alloc().initWithContentsOfFile_byReference_(sound_path, True)
            if sound is None:
                raise OSError(f"Could not load {sound_path}")
            self._sounds[sound_path] = sound
        return sound

    def _play_sound(self, sound_path: str) -> None:
        if not self.config.sounds:
            return
        try:
            sound = self._load_sound(sound_path)
            # In-process playback starts immediately, unlike spawning afplay.
            if sound.isPlaying():
                sound.stop()
            if sound.play():
                return
        except Exception:  # noqa: BLE001 - fall back to afplay on any failure
            logging.debug("NSSound playback failed; falling back to afplay.", exc_info=True)
        try:
            subprocess.Popen(
                ["/usr/bin/afplay", sound_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            logging.debug("afplay is unavailable; skipping sound.")

    def _warn_input_monitoring(self) -> None:
        from .permissions import PermissionState, input_monitoring_state

        if input_monitoring_state() == PermissionState.GRANTED:
            # Just a quiet keyboard after launch, not a permission problem.
            logging.debug("No keyboard events yet; Input Monitoring is granted.")
            return
        logging.warning(
            "No keyboard events observed. If %s does not work, grant Input Monitoring to %s.",
            hotkey_title(self.config.hotkey),
            permission_target_description(),
        )

    def _set_status(self, status: str) -> None:
        with self._state_lock:
            self._status = status
            callback = self._status_callback
            if callback is None:
                return
            try:
                callback(status)
            except Exception:
                # Status rendering must never terminate a hotkey, VAD, or
                # transcription worker.
                logging.exception("Status callback failed for state %s", status)


def _run_main_loop_for(seconds: float) -> None:
    """Wait while letting AppKit deliver notifications.

    Without a running main run loop, NSWorkspace never learns that another app
    came to the front, so frontmost-app checks for spacing and undo would go
    stale in the foreground ``--no-menubar`` service.
    """

    try:
        from Foundation import NSDate, NSRunLoop

        NSRunLoop.currentRunLoop().runUntilDate_(NSDate.dateWithTimeIntervalSinceNow_(seconds))
    except ImportError:
        time.sleep(seconds)
