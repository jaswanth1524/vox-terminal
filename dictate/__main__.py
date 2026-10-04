from __future__ import annotations

import argparse
import logging
import queue
import signal
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .network import install_runtime_network_policy, is_provisioning_process

# This must run before importing engine and Hugging Face-adjacent modules.
install_runtime_network_policy()

from .config import AppConfig, load_config  # noqa: E402
from .doctor import permission_target_description, running_app_bundle  # noqa: E402
from .engines import TranscriptionEngine, build_engine  # noqa: E402
from .history import TranscriptHistory  # noqa: E402
from .hotkey import HotkeyCallbacks, RightOptionHoldListener  # noqa: E402
from .injector import InjectionError, TextInjector, build_injector  # noqa: E402
from .latency import LatencyHistory, LatencySample  # noqa: E402
from .paths import DEFAULT_PATHS  # noqa: E402
from .postprocess import TranscriptPostprocessor, voiced_seconds  # noqa: E402
from .recorder import AudioCaptureError, Recorder, Recording  # noqa: E402
from .transcriber import ModelUnavailableError  # noqa: E402
from .vad import StreamingEnergyVad  # noqa: E402

START_SOUND = "/System/Library/Sounds/Tink.aiff"
STOP_SOUND = "/System/Library/Sounds/Pop.aiff"
# A healthy input callback fires every ~10-30 ms; this long a gap means the device died.
AUDIO_STALL_SECONDS = 2.0
StatusCallback = Callable[[str], None]


def main() -> int:
    parser = argparse.ArgumentParser(description="Local macOS push-to-talk dictation")
    parser.add_argument(
        "--no-menubar",
        action="store_true",
        help="run as a foreground CLI service without the rumps menu bar",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="run local dependency and macOS permission diagnostics",
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="explicitly download the configured model in a temporary online process",
    )
    parser.add_argument(
        "--performance-audit",
        action="store_true",
        help="measure local latency, memory growth, and app bundle size",
    )
    parser.add_argument("--iterations", type=int, default=100, help=argparse.SUPPRESS)
    parser.add_argument("--app-path", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--provision-model",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--engine",
        choices=("whisper", "parakeet"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--model",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--language",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    if args.self_test:
        from . import __version__, menubar, settings

        del menubar, settings
        if __version__ == "0+unknown":
            logging.error("Vox Terminal package metadata is missing from the app bundle.")
            return 1
        print(f"Vox Terminal {__version__} app bundle self-test: OK")
        return 0

    from .logging_config import configure_logging

    configure_logging(
        foreground=(
            args.no_menubar
            or args.doctor
            or args.download_model
            or args.provision_model
            or args.performance_audit
        )
    )

    if args.provision_model:
        if not is_provisioning_process():
            logging.error("Refusing unauthorized model provisioning process.")
            return 2
        if args.engine is None or args.model is None or args.language is None:
            logging.error("Provisioning requires an engine, model, and language.")
            return 2
        from .model_manager import provision_model

        try:
            provision_model(args.engine, args.model, args.language)
        except Exception as exc:
            logging.error("Model download failed: %s", exc)
            return 1
        print("Model is available in the local cache.")
        return 0

    if args.doctor:
        from .doctor import main as doctor_main

        return doctor_main()

    if args.performance_audit:
        from .performance_audit import main as performance_main

        audit_args = ["--iterations", str(args.iterations)]
        # The audit's default is a repository-relative dist/ path, which does not
        # exist when the installed app runs it.
        app_path = args.app_path or running_app_bundle()
        if app_path is not None:
            audit_args.extend(["--app-path", str(app_path)])
        if args.json:
            audit_args.append("--json")
        return performance_main(audit_args)

    try:
        config = load_config(strict=False)
    except Exception as exc:
        logging.error("Configuration error: %s", exc)
        return 2

    if args.download_model:
        from .model_manager import ModelManager

        manager = ModelManager(
            config.engine,
            config.selected_model,
            config.language,
        )
        try:
            manager.download()
        except Exception as exc:
            logging.error("Model download failed: %s", exc)
            return 1
        print("Model is available in the local cache.")
        return 0

    if args.no_menubar:
        service = DictateService(
            config,
            latency_history=LatencyHistory(storage_path=DEFAULT_PATHS.latency_file),
        )
        return service.run_forever()

    from .controller import AppController
    from .menubar import DictateMenuBar

    try:
        controller = AppController()
    except Exception as exc:
        logging.error("Configuration error: %s", exc)
        return 2
    try:
        DictateMenuBar(controller).run()
    except Exception as exc:
        logging.exception("Menu-bar event loop failed: %s", exc)
        controller.stop()
        return 1
    return 0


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
        self.recorder = recorder or Recorder(max_seconds=config.max_recording_seconds)
        self.transcriber = transcriber or build_engine(config)
        self.injector = injector or build_injector(
            paste_mode=config.paste_mode,
            restore_clipboard=config.restore_clipboard,
        )
        self.history = history or TranscriptHistory(config.history_size)
        self.latency_history = latency_history or LatencyHistory()
        self.postprocessor = postprocessor or TranscriptPostprocessor(
            replacement_rules=config.replacement_rules,
            voice_macros=config.voice_macros,
            voice_commands_enabled=config.voice_commands_enabled,
        )
        self.vad_auto_stop = vad_auto_stop or StreamingEnergyVad(
            silence_seconds=config.vad_silence_seconds,
            min_speech_seconds=config.vad_min_speech_seconds,
            speech_rms_threshold=config.silence_rms_threshold,
        )
        self._status_callback = status_callback
        self._status = "stopped"
        # Serializes status transitions coming from hotkey, VAD, timer, and worker threads.
        self._state_lock = threading.RLock()
        self._recording_lock = threading.Lock()
        self._recording_generation = 0
        # Held while one transcription job runs; stop() waits on it before closing the model.
        self._transcribing = threading.Lock()
        self._jobs: queue.SimpleQueue[_TranscriptionJob | None] = queue.SimpleQueue()
        self._queued_jobs = 0
        self._worker: threading.Thread | None = None
        self._shutdown = threading.Event()
        self._listener: RightOptionHoldListener | None = None
        self._max_timer: threading.Timer | None = None
        self._vad_lock = threading.Lock()
        self._vad_stop_event: threading.Event | None = None
        self._vad_thread: threading.Thread | None = None
        self._sounds: dict[str, object] = {}
        self.last_error: str | None = None

    @property
    def status(self) -> str:
        return self._status

    def set_status_callback(self, callback: StatusCallback | None) -> None:
        self._status_callback = callback
        if callback is not None:
            callback(self._status)

    def start(self) -> bool:
        self.last_error = None
        self._set_status("loading")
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
            self._set_status("error")
            return False
        except Exception as exc:
            logging.exception("Model startup failed: %s", exc)
            self.last_error = f"Model startup failed: {exc}"
            self._set_status("error")
            return False

        self._listener = RightOptionHoldListener(
            HotkeyCallbacks(
                on_press=self._on_hotkey_press,
                on_release=self._on_hotkey_release,
                on_no_events=self._warn_input_monitoring,
            )
        )
        try:
            self._listener.start()
        except Exception as exc:
            logging.exception("Could not start global hotkey listener: %s", exc)
            self.last_error = f"Could not start the global hotkey: {exc}"
            self._set_status("error")
            return False

        self._set_status("idle")
        logging.info("Vox Terminal is ready. Hotkey mode: %s.", self.config.mode)
        return True

    def run_forever(self) -> int:
        self._install_signal_handlers()
        if not self.start():
            return 1
        try:
            while not self._shutdown.is_set():
                time.sleep(0.25)
        except KeyboardInterrupt:
            self._shutdown.set()
        finally:
            self.stop()
        return 0

    def stop(self) -> None:
        self._shutdown.set()
        self._cancel_max_timer()
        self._stop_vad_monitor()
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception as exc:
                logging.warning("Could not stop hotkey listener: %s", exc)
            self._listener = None
        with self._recording_lock:
            if self.recorder.is_recording:
                try:
                    self.recorder.stop()
                except Exception as exc:
                    logging.warning("Could not stop active recording: %s", exc)
        # Wake the worker so it exits; queued jobs are dropped after shutdown.
        self._jobs.put(None)
        with self._transcribing:
            close = getattr(self.transcriber, "close", None)
            if close is not None:
                try:
                    close()
                except Exception as exc:
                    logging.warning("Could not close transcription engine: %s", exc)
        self._set_status("stopped")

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

    def _on_hotkey_press(self) -> None:
        if self.config.mode == "toggle" and self.recorder.is_recording:
            self._finish_recording("toggle stop")
            return
        self._begin_recording()

    def _on_hotkey_release(self) -> None:
        if self.config.mode == "hold":
            self._finish_recording("hotkey release")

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
                self._set_status("error")
                return
            except Exception as exc:
                logging.exception("Could not start recording: %s", exc)
                self.last_error = f"Could not start recording: {exc}"
                self._set_status("error")
                return
            self._recording_generation += 1
            generation = self._recording_generation
            self._start_max_timer(generation)
            self._start_vad_monitor(generation)
            self._set_status("recording")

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
                self._set_status("error")
            finally:
                self._cancel_max_timer()
                vad_thread = self._detach_vad_monitor()
        # Join outside the lock: the VAD thread may itself be waiting for it.
        self._join_vad_monitor(vad_thread)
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
                self._set_status("transcribing")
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

    def _start_vad_monitor(self, generation: int | None = None) -> None:
        self._stop_vad_monitor()
        if self.config.mode != "toggle" or not self.config.vad_auto_stop:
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
        thread = self._vad_thread
        self._vad_stop_event = None
        self._vad_thread = None
        return thread

    def _join_vad_monitor(self, thread: threading.Thread | None) -> None:
        if (
            thread is not None
            and thread.is_alive()
            and threading.current_thread() is not thread
        ):
            thread.join(timeout=1.0)

    def _stop_vad_monitor(self) -> None:
        self._join_vad_monitor(self._detach_vad_monitor())

    def _vad_monitor_loop(
        self,
        stop_event: threading.Event,
        generation: int | None = None,
    ) -> None:
        logging.info("VAD auto-stop monitor started.")
        while not stop_event.wait(self.config.vad_poll_seconds):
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
                except Exception as exc:
                    logging.warning("VAD auto-stop failed; continuing recording: %s", exc)
                    return
            if decision.should_stop:
                logging.info(
                    "VAD auto-stop after %.2fs trailing silence.",
                    decision.trailing_silence_seconds,
                )
                self._finish_recording("VAD auto-stop", generation)
                return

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
        with self._transcribing:
            if self._shutdown.is_set():
                # The engine may already be closed; never reload it from a stale job.
                logging.info("Dropping recording after shutdown.")
                return
            with self._state_lock:
                if self._status != "transcribing" and not self.recorder.is_recording:
                    self._set_status("transcribing")
            try:
                self._run_job(recording, release_started_ns, finalized_ns)
            except InjectionError as exc:
                logging.error("%s", exc)
                self.last_error = str(exc)
                self._set_status("error")
            except Exception as exc:
                logging.exception("Transcription failed: %s", exc)
                self.last_error = f"Transcription failed: {exc}"
                self._set_status("error")
            finally:
                self._settle_status()

    def _run_job(
        self,
        recording: Recording,
        release_started_ns: int,
        finalized_ns: int,
    ) -> None:
        logging.info("Transcribing %.2fs of audio...", recording.duration_seconds)
        inference_started_ns = time.perf_counter_ns()
        transcript = self.transcriber.transcribe(recording.audio)
        inference_finished_ns = time.perf_counter_ns()
        speech_detected = (
            voiced_seconds(
                recording.audio,
                recording.sample_rate,
                silence_rms_threshold=self.config.silence_rms_threshold,
            )
            >= self.config.vad_min_speech_seconds
        )
        cleaned = self.postprocessor.process(
            transcript,
            rms=recording.rms,
            silence_rms_threshold=self.config.silence_rms_threshold,
            speech_detected=speech_detected,
        )
        if not cleaned:
            logging.info("No speech detected; nothing pasted.")
            return
        postprocess_finished_ns = time.perf_counter_ns()
        # Record first so a failed paste never loses the transcript.
        self.history.add(cleaned)
        self.injector.inject(cleaned)
        paste_finished_ns = time.perf_counter_ns()
        sample = LatencySample(
            engine=getattr(self.transcriber, "name", self.config.engine),
            audio_ms=recording.duration_seconds * 1_000,
            finalize_ms=(finalized_ns - release_started_ns) / 1_000_000,
            inference_ms=(inference_finished_ns - inference_started_ns) / 1_000_000,
            postprocess_ms=(postprocess_finished_ns - inference_finished_ns) / 1_000_000,
            paste_ms=(paste_finished_ns - postprocess_finished_ns) / 1_000_000,
            total_ms=(paste_finished_ns - release_started_ns) / 1_000_000,
        )
        self.latency_history.add(sample)
        logging.info(
            "Latency engine=%s audio_ms=%.0f finalize_ms=%.1f inference_ms=%.1f "
            "postprocess_ms=%.1f paste_ms=%.1f total_ms=%.1f",
            sample.engine,
            sample.audio_ms,
            sample.finalize_ms,
            sample.inference_ms,
            sample.postprocess_ms,
            sample.paste_ms,
            sample.total_ms,
        )
        logging.info("Pasted transcript (%d chars).", len(cleaned))

    def _settle_status(self) -> None:
        """Return to idle once no recording or queued transcription remains."""

        with self._state_lock:
            if self._status in {"error", "stopped"}:
                return
            if self.recorder.is_recording:
                return
            if self._queued_jobs > 0:
                self._set_status("transcribing")
                return
            self._set_status("idle")

    def _load_sound(self, sound_path: str) -> object:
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
        except Exception:
            logging.debug("NSSound playback failed; falling back to afplay.", exc_info=True)
        try:
            subprocess.Popen(
                ["afplay", sound_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            logging.debug("afplay is unavailable; skipping sound.")

    def _warn_input_monitoring(self) -> None:
        logging.warning(
            "No keyboard events observed. If Right Option does not work, grant "
            "Input Monitoring to %s.",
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


if __name__ == "__main__":
    raise SystemExit(main())
