from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from dictate.config import AppConfig, PhraseRule
from dictate.history import TranscriptHistory
from dictate.injector import FrontmostApp, InjectionError
from dictate.latency import LatencyHistory
from dictate.recorder import AudioCaptureError, Recording
from dictate.service import DictateService
from dictate.transcriber import ModelUnavailableError


class FakeRecorder:
    def __init__(self, duration: float = 0.1) -> None:
        self.duration = duration
        self.sample_rate = 16_000
        self.is_recording = False
        self.starts = 0
        self.stops = 0

    def start(self) -> None:
        self.starts += 1
        self.is_recording = True

    def stop(self) -> Recording:
        self.stops += 1
        self.is_recording = False
        now = time.monotonic()
        return Recording(
            audio=np.zeros(int(self.duration * 16_000), dtype=np.float32),
            sample_rate=16_000,
            started_at=now - self.duration,
            stopped_at=now,
        )

    def snapshot(self) -> Recording:
        now = time.monotonic()
        return Recording(
            audio=np.ones(16_000, dtype=np.float32),
            sample_rate=16_000,
            started_at=now - 1,
            stopped_at=now,
        )

    def read_new_audio(self) -> np.ndarray:
        return np.ones(16_000, dtype=np.float32)


class FakeTranscriber:
    def __init__(self) -> None:
        self.loads = 0
        self.calls = 0

    def load(self) -> None:
        self.loads += 1

    def transcribe(self, audio: np.ndarray) -> str:
        del audio
        self.calls += 1
        return "hello"

    def close(self) -> None:
        pass


class FakeInjector:
    def __init__(self) -> None:
        self.injected: list[str] = []

    def inject(self, text: str) -> None:
        self.injected.append(text)


class LoudRecorder(FakeRecorder):
    def stop(self) -> Recording:
        recording = super().stop()
        return Recording(
            audio=np.ones_like(recording.audio),
            sample_rate=recording.sample_rate,
            started_at=recording.started_at,
            stopped_at=recording.stopped_at,
        )


class BlockingTranscriber(FakeTranscriber):
    """Hold the first transcription until released, then return queued texts."""

    def __init__(self, texts: list[str]) -> None:
        super().__init__()
        self.texts = list(texts)
        self.started = threading.Event()
        self.release = threading.Event()

    def transcribe(self, audio: np.ndarray) -> str:
        del audio
        self.calls += 1
        self.started.set()
        self.release.wait(2)
        return self.texts.pop(0)


class CountingInjector(FakeInjector):
    def __init__(self, expected: int) -> None:
        super().__init__()
        self.expected = expected
        self.done = threading.Event()

    def inject(self, text: str) -> None:
        super().inject(text)
        if len(self.injected) >= self.expected:
            self.done.set()


def _recording(audio: np.ndarray | None = None) -> Recording:
    now = time.monotonic()
    return Recording(
        audio=np.ones(160, dtype=np.float32) if audio is None else audio,
        sample_rate=16_000,
        started_at=now - 1,
        stopped_at=now,
    )


class FakeVadAutoStop:
    def __init__(self, should_stop: bool = True) -> None:
        self.should_stop = should_stop
        self.calls = 0

    def reset(self) -> None:
        pass

    def process(self, audio: np.ndarray, *, sample_rate: int) -> object:
        del audio, sample_rate
        self.calls += 1
        return SimpleNamespace(
            should_stop=self.should_stop,
            trailing_silence_seconds=1.0,
        )


class ServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        # Never consult the real frontmost app; spacing and undo tests opt in.
        patcher = mock.patch("dictate.service.frontmost_app", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_toggle_press_starts_then_stops(self) -> None:
        recorder = FakeRecorder(duration=0.1)
        service = DictateService(
            AppConfig(mode="toggle", sounds=False, min_recording_ms=300),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        service._on_hotkey_press()
        service._on_hotkey_press()

        self.assertEqual(recorder.starts, 1)
        self.assertEqual(recorder.stops, 1)
        self.assertEqual(service.status, "idle")

    def test_hold_release_ignores_short_recording(self) -> None:
        recorder = FakeRecorder(duration=0.1)
        transcriber = FakeTranscriber()
        service = DictateService(
            AppConfig(mode="hold", sounds=False, min_recording_ms=300),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        service._on_hotkey_press()
        service._on_hotkey_release()

        self.assertEqual(recorder.starts, 1)
        self.assertEqual(recorder.stops, 1)
        self.assertEqual(transcriber.calls, 0)
        self.assertEqual(service.status, "idle")

    def test_press_while_transcribing_records_and_queues(self) -> None:
        recorder = LoudRecorder(duration=1.0)
        transcriber = BlockingTranscriber(["first", "second"])
        injector = CountingInjector(expected=2)
        service = DictateService(
            AppConfig(mode="hold", sounds=False),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
        )

        service._on_hotkey_press()
        service._on_hotkey_release()
        self.assertTrue(transcriber.started.wait(2))
        service._on_hotkey_press()
        self.assertEqual(service.status, "recording")
        service._on_hotkey_release()
        transcriber.release.set()

        self.assertTrue(injector.done.wait(2))
        self.assertEqual(recorder.starts, 2)
        self.assertEqual(injector.injected, ["first", "second"])
        service.stop()

    def test_status_returns_to_idle_after_queue_drains(self) -> None:
        transcriber = BlockingTranscriber(["one"])
        statuses: list[str] = []
        idle = threading.Event()

        def record_status(status: str) -> None:
            statuses.append(status)
            if status == "idle" and "transcribing" in statuses:
                idle.set()

        service = DictateService(
            AppConfig(mode="hold", sounds=False),
            recorder=LoudRecorder(duration=1.0),  # type: ignore[arg-type]
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=FakeInjector(),
            status_callback=record_status,
        )

        service._on_hotkey_press()
        service._on_hotkey_release()
        transcriber.release.set()

        self.assertTrue(idle.wait(2))
        self.assertEqual(statuses[-3:], ["recording", "transcribing", "idle"])
        service.stop()

    def test_recording_finished_after_stop_starts_no_worker(self) -> None:
        recorder = LoudRecorder(duration=1.0)
        service = DictateService(
            AppConfig(mode="hold", sounds=False),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        service.stop()
        recorder.is_recording = True

        service._finish_recording("late release")

        self.assertIsNone(service._worker)

    def test_failed_paste_keeps_transcript_in_history(self) -> None:
        class FailingInjector:
            def inject(self, text: str) -> None:
                raise InjectionError("Accessibility permission is required")

        history = TranscriptHistory(max_size=5)
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FailingInjector(),
            history=history,
        )

        with self.assertLogs(level="ERROR"):
            service._transcribe_and_inject(_recording())

        self.assertEqual([entry.text for entry in history.entries()], ["hello"])
        self.assertEqual(service.status, "error")
        self.assertIn("Accessibility", service.last_error or "")
        self.assertEqual(service.latency_history.samples(), ())

    def test_job_after_stop_does_not_reload_or_transcribe(self) -> None:
        transcriber = FakeTranscriber()
        injector = FakeInjector()
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
        )
        service.stop()

        service._transcribe_and_inject(_recording())

        self.assertEqual(transcriber.calls, 0)
        self.assertEqual(transcriber.loads, 0)
        self.assertEqual(injector.injected, [])
        self.assertEqual(service.status, "stopped")

    def test_queued_jobs_are_dropped_on_stop(self) -> None:
        transcriber = BlockingTranscriber(["first", "second"])
        injector = FakeInjector()
        service = DictateService(
            AppConfig(mode="hold", sounds=False),
            recorder=LoudRecorder(duration=1.0),  # type: ignore[arg-type]
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
        )
        service._on_hotkey_press()
        service._on_hotkey_release()
        self.assertTrue(transcriber.started.wait(2))
        service._on_hotkey_press()
        service._on_hotkey_release()

        stopper = threading.Thread(target=service.stop)
        stopper.start()
        self.assertTrue(service._shutdown.wait(2))
        transcriber.release.set()
        stopper.join(2)
        service._worker.join(2)  # type: ignore[union-attr]

        self.assertEqual(transcriber.calls, 1)
        self.assertEqual(service.status, "stopped")

    def test_late_timer_from_previous_recording_is_ignored(self) -> None:
        recorder = FakeRecorder(duration=0.1)
        service = DictateService(
            AppConfig(mode="hold", sounds=False, min_recording_ms=300),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        service._on_hotkey_press()
        stale_generation = service._recording_generation
        service._on_hotkey_release()
        service._on_hotkey_press()

        service._on_max_recording_time(stale_generation)

        self.assertTrue(recorder.is_recording)
        self.assertEqual(recorder.stops, 1)
        service.stop()

    def test_vad_reacts_to_new_audio_without_waiting_for_the_poll(self) -> None:
        class SignallingRecorder(FakeRecorder):
            def wait_for_audio(self, timeout: float) -> bool:
                del timeout
                time.sleep(0.005)  # a block of audio arrives
                return True

        recorder = SignallingRecorder(duration=1.0)
        service = DictateService(
            AppConfig(mode="toggle", sounds=False, vad_poll_seconds=60),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
            vad_auto_stop=FakeVadAutoStop(should_stop=True),  # type: ignore[arg-type]
        )

        service._on_hotkey_press()
        deadline = time.monotonic() + 2
        while recorder.is_recording and time.monotonic() < deadline:
            time.sleep(0.005)

        self.assertFalse(recorder.is_recording)  # stopped long before the 60 s poll
        service.stop()

    def test_vad_passes_are_throttled_when_audio_signals_constantly(self) -> None:
        class FloodingRecorder(FakeRecorder):
            def wait_for_audio(self, timeout: float) -> bool:
                del timeout
                return True  # a new block "arrived" every time we ask

        vad = FakeVadAutoStop(should_stop=False)
        service = DictateService(
            AppConfig(mode="toggle", sounds=False, vad_poll_seconds=0.25),
            recorder=FloodingRecorder(duration=1.0),  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
            vad_auto_stop=vad,  # type: ignore[arg-type]
        )

        service._on_hotkey_press()
        time.sleep(0.3)
        service._on_hotkey_press()

        # About one pass per 50 ms, not thousands.
        self.assertGreaterEqual(vad.calls, 2)
        self.assertLessEqual(vad.calls, 8)
        service.stop()

    def test_each_recording_gets_a_fresh_vad_stop_event(self) -> None:
        recorder = FakeRecorder(duration=0.1)
        service = DictateService(
            AppConfig(
                mode="toggle",
                sounds=False,
                min_recording_ms=300,
                vad_poll_seconds=60,
            ),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
            vad_auto_stop=FakeVadAutoStop(should_stop=False),  # type: ignore[arg-type]
        )
        service._on_hotkey_press()
        first_event = service._vad_stop_event
        service._on_hotkey_press()
        service._on_hotkey_press()
        second_event = service._vad_stop_event

        self.assertIsNotNone(first_event)
        self.assertIsNot(first_event, second_event)
        self.assertTrue(first_event.is_set())  # type: ignore[union-attr]
        self.assertFalse(second_event.is_set())  # type: ignore[union-attr]
        service.stop()

    def test_spoken_thank_you_is_pasted(self) -> None:
        transcriber = FakeTranscriber()
        transcriber.transcribe = lambda _audio: "Thank you."
        injector = FakeInjector()
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
        )
        speech = (0.05 * np.sin(np.arange(16_000) * 0.3)).astype(np.float32)

        service._transcribe_and_inject(_recording(speech))

        self.assertEqual(injector.injected, ["Thank you."])

    def test_thank_you_from_background_noise_is_dropped(self) -> None:
        transcriber = FakeTranscriber()
        transcriber.transcribe = lambda _audio: "Thank you."
        injector = FakeInjector()
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
        )
        noise = np.full(16_000, 0.004, dtype=np.float32)

        service._transcribe_and_inject(_recording(noise))

        self.assertEqual(injector.injected, [])

    def test_stalled_input_device_stops_toggle_recording(self) -> None:
        class StalledRecorder(LoudRecorder):
            def seconds_since_audio(self) -> float:
                return 10.0

        recorder = StalledRecorder(duration=0.0)
        stopped = threading.Event()
        original_stop = recorder.stop

        def stop() -> Recording:
            recording = original_stop()
            stopped.set()
            return recording

        recorder.stop = stop  # type: ignore[method-assign]
        service = DictateService(
            AppConfig(mode="toggle", sounds=False, vad_poll_seconds=0.001),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
            vad_auto_stop=FakeVadAutoStop(should_stop=False),  # type: ignore[arg-type]
        )

        with self.assertLogs(level="WARNING") as logs:
            service._on_hotkey_press()
            self.assertTrue(stopped.wait(2))
            service._stop_vad_monitor()

        self.assertIn("No audio from the input device", "\n".join(logs.output))
        self.assertIn("microphone stopped", (service.last_error or "").lower())
        self.assertEqual(service.status, "idle")
        service.stop()

    def test_reconfigure_rebuilds_only_changed_components(self) -> None:
        injector = FakeInjector()
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=injector,
        )
        postprocessor = service.postprocessor

        service.reconfigure(AppConfig(sounds=True))
        self.assertIs(service.injector, injector)
        self.assertIs(service.postprocessor, postprocessor)
        self.assertTrue(service.config.sounds)

        service.reconfigure(AppConfig(sounds=True, paste_mode="keystroke"))
        self.assertIsNot(service.injector, injector)

        service.reconfigure(
            AppConfig(sounds=True, paste_mode="keystroke", voice_commands_enabled=False)
        )
        self.assertIsNot(service.postprocessor, postprocessor)

    def test_reconfigure_updates_whisper_language_and_prompt_in_place(self) -> None:
        transcriber = FakeTranscriber()
        transcriber.language = "en"  # type: ignore[attr-defined]
        transcriber.initial_prompt = None  # type: ignore[attr-defined]
        service = DictateService(
            AppConfig(sounds=False, engine="whisper"),
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        new = AppConfig(
            sounds=False, engine="whisper", language="fr", custom_vocabulary=("Kubernetes",)
        )
        service.reconfigure(new)

        self.assertIs(service.transcriber, transcriber)
        self.assertEqual(transcriber.language, "fr")  # type: ignore[attr-defined]
        self.assertEqual(transcriber.initial_prompt, new.whisper_initial_prompt)  # type: ignore[attr-defined]

    def test_reconfigure_updates_parakeet_trim_threshold_in_place(self) -> None:
        transcriber = FakeTranscriber()
        transcriber.trim_rms_threshold = 0.01  # type: ignore[attr-defined]
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        service.reconfigure(AppConfig(sounds=False, silence_rms_threshold=0.004))

        self.assertAlmostEqual(transcriber.trim_rms_threshold, 0.02)  # type: ignore[attr-defined]

    def test_failed_hotkey_swap_keeps_the_old_listener(self) -> None:
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        old_listener = mock.Mock()
        service._listener = old_listener

        with (
            mock.patch.object(
                service, "_start_hotkey_listener", side_effect=RuntimeError("tap refused")
            ),
            self.assertRaisesRegex(RuntimeError, "tap refused"),
        ):
            service.reconfigure(AppConfig(sounds=False, hotkey="f14"))

        self.assertIs(service._listener, old_listener)
        old_listener.stop.assert_not_called()
        self.assertEqual(service.config.hotkey, "right_option")

    def test_reconfigure_refuses_engine_changes(self) -> None:
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        with self.assertRaisesRegex(ValueError, "restart"):
            service.reconfigure(AppConfig(engine="whisper"))

    def test_paste_text_reports_injection_failure(self) -> None:
        class FailingInjector:
            def inject(self, text: str) -> None:
                raise InjectionError("Accessibility permission is required")

        service = DictateService(
            AppConfig(sounds=False),
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FailingInjector(),
        )

        with self.assertLogs(level="ERROR"):
            service.paste_text("again")

        self.assertEqual(service.status, "error")

    def test_hybrid_tap_latches_until_next_press(self) -> None:
        recorder = LoudRecorder(duration=1.0)
        service = DictateService(
            AppConfig(mode="hybrid", sounds=False, vad_auto_stop=False),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        service._on_hotkey_press()
        service._on_hotkey_release()  # immediate release: a tap
        self.assertTrue(recorder.is_recording)

        service._on_hotkey_press()
        self.assertFalse(recorder.is_recording)
        self.assertEqual(recorder.starts, 1)
        service.stop()

    def test_hybrid_hold_stops_on_release(self) -> None:
        recorder = LoudRecorder(duration=1.0)
        service = DictateService(
            AppConfig(mode="hybrid", sounds=False),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        service._on_hotkey_press()
        service._press_started_at = time.monotonic() - 1.0  # held for a second
        service._on_hotkey_release()

        self.assertFalse(recorder.is_recording)
        service.stop()

    def test_hybrid_uses_key_event_times_not_handling_times(self) -> None:
        recorder = LoudRecorder(duration=1.0)
        service = DictateService(
            AppConfig(mode="hybrid", sounds=False, vad_auto_stop=False),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        key_down = time.monotonic() - 5.0  # handled long after the key moved

        service._on_hotkey_press(key_down)
        service._on_hotkey_release(key_down + 0.1)  # a 100 ms tap

        self.assertTrue(recorder.is_recording)  # latched, not stopped as a hold
        service._on_hotkey_press(key_down + 1.0)
        self.assertFalse(recorder.is_recording)
        service.stop()

    def test_hybrid_tap_starts_vad_auto_stop(self) -> None:
        service = DictateService(
            AppConfig(mode="hybrid", sounds=False, vad_poll_seconds=60),
            recorder=LoudRecorder(duration=1.0),  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
            vad_auto_stop=FakeVadAutoStop(should_stop=False),  # type: ignore[arg-type]
        )

        service._on_hotkey_press()
        self.assertIsNone(service._vad_thread)
        service._on_hotkey_release()

        self.assertIsNotNone(service._vad_thread)
        service.stop()

    def test_escape_discards_recording_without_transcribing(self) -> None:
        recorder = LoudRecorder(duration=1.0)
        transcriber = FakeTranscriber()
        service = DictateService(
            AppConfig(mode="toggle", sounds=False, vad_auto_stop=False),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        service._on_hotkey_press()
        service._cancel_recording()
        service._cancel_recording()  # Esc while idle is a no-op

        self.assertFalse(recorder.is_recording)
        self.assertEqual(recorder.stops, 1)
        self.assertIsNone(service._worker)
        self.assertEqual(transcriber.calls, 0)
        self.assertEqual(service.status, "idle")
        service.stop()

    def test_consecutive_dictations_in_same_app_are_space_joined(self) -> None:
        transcriber = FakeTranscriber()
        texts = iter(["First part.", "Second part"])
        transcriber.transcribe = lambda _audio: next(texts)
        injector = FakeInjector()
        history = TranscriptHistory(max_size=5)
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
            history=history,
        )
        service._frontmost_app = lambda: FrontmostApp(42, None)

        service._transcribe_and_inject(_recording())
        service._transcribe_and_inject(_recording())

        self.assertEqual(injector.injected, ["First part.", " Second part"])
        self.assertEqual([e.text for e in history.entries()], ["Second part", "First part."])

    def test_delete_that_removes_previous_dictation(self) -> None:
        transcriber = FakeTranscriber()
        texts = iter(["Hello there", "Delete that."])
        transcriber.transcribe = lambda _audio: next(texts)
        injector = FakeInjector()
        deleted: list[int] = []
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
        )
        service._frontmost_app = lambda: FrontmostApp(42, None)
        service._delete_backward = deleted.append

        service._transcribe_and_inject(_recording())
        service._transcribe_and_inject(_recording())

        self.assertEqual(injector.injected, ["Hello there"])
        self.assertEqual(deleted, [11])
        self.assertIsNone(service._last_insertion)
        self.assertEqual(service.status, "idle")

    def test_undo_in_another_app_is_refused(self) -> None:
        injector = FakeInjector()
        deleted: list[int] = []
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=injector,
        )
        pids = iter([42, 99])
        service._frontmost_app = lambda: FrontmostApp(next(pids), None)
        service._delete_backward = deleted.append
        notices: list[str] = []
        service.set_notice_callback(notices.append)
        service._transcribe_and_inject(_recording())

        self.assertFalse(service.undo_last_insertion())

        self.assertEqual(deleted, [])
        # A safety refusal is a notice, not an error state.
        self.assertEqual(service.status, "idle")
        self.assertEqual(len(notices), 1)
        self.assertIn("only in the app", notices[0])

    def test_macro_keys_are_pressed_after_the_text_and_block_undo(self) -> None:
        class KeyInjector(FakeInjector):
            def __init__(self) -> None:
                super().__init__()
                self.events: list[object] = []

            def inject(self, text: str) -> None:
                super().inject(text)
                self.events.append(text)

            def press_keys(self, keys: tuple[str, ...]) -> None:
                self.events.append(keys)

        transcriber = FakeTranscriber()
        transcriber.transcribe = lambda _audio: "Send it"  # type: ignore[method-assign]
        injector = KeyInjector()
        service = DictateService(
            AppConfig(
                sounds=False,
                voice_macros=(PhraseRule("send it", "Thanks{return}"),),
            ),
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
        )

        service._transcribe_and_inject(_recording())

        self.assertEqual(injector.events, ["Thanks", ("return",)])
        self.assertEqual(service.history.latest().text, "Thanks")  # type: ignore[union-attr]
        self.assertIsNone(service._last_insertion)

    def test_key_only_macro_presses_without_pasting(self) -> None:
        class KeyInjector(FakeInjector):
            def __init__(self) -> None:
                super().__init__()
                self.keys: list[tuple[str, ...]] = []

            def press_keys(self, keys: tuple[str, ...]) -> None:
                self.keys.append(keys)

        transcriber = FakeTranscriber()
        transcriber.transcribe = lambda _audio: "Submit."  # type: ignore[method-assign]
        injector = KeyInjector()
        service = DictateService(
            AppConfig(sounds=False, voice_macros=(PhraseRule("submit", "{enter}"),)),
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
        )

        service._transcribe_and_inject(_recording())

        self.assertEqual(injector.injected, [])
        self.assertEqual(injector.keys, [("return",)])
        self.assertIsNone(service.history.latest())

    def test_keep_microphone_open_opens_on_start_and_closes_on_stop(self) -> None:
        class PersistentRecorder(FakeRecorder):
            def __init__(self) -> None:
                super().__init__()
                self.opens = 0
                self.closes = 0

            def open(self) -> None:
                self.opens += 1

            def close(self) -> None:
                self.closes += 1

        recorder = PersistentRecorder()
        service = DictateService(
            AppConfig(sounds=False, keep_microphone_open=True),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        with mock.patch("dictate.service.HotkeyListener"):
            self.assertTrue(service.start())
        service.stop()

        self.assertEqual((recorder.opens, recorder.closes), (1, 1))

    def test_live_preview_streams_text_then_hides(self) -> None:
        class PreviewRecorder(LoudRecorder):
            def audio_since(self, offset: int) -> tuple[np.ndarray, int]:
                return np.ones(800, dtype=np.float32), offset + 800

        class Stream:
            def __init__(self) -> None:
                self.fed = 0
                self.closed = False

            def feed(self, audio: np.ndarray) -> str:
                self.fed += audio.size
                return f"heard {self.fed}"

            def close(self) -> None:
                self.closed = True

        class PreviewTranscriber(FakeTranscriber):
            def __init__(self) -> None:
                super().__init__()
                self.stream = Stream()

            def open_preview(self) -> Stream:
                return self.stream

        shown: list[str | None] = []
        got_text = threading.Event()

        def on_preview(text: str | None) -> None:
            shown.append(text)
            if text:
                got_text.set()

        transcriber = PreviewTranscriber()
        service = DictateService(
            AppConfig(mode="hold", sounds=False, live_preview=True),
            recorder=PreviewRecorder(duration=1.0),  # type: ignore[arg-type]
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        service.set_preview_callback(on_preview)

        with mock.patch("dictate.service.PREVIEW_INTERVAL_SECONDS", 0.001):
            service._on_hotkey_press()
            self.assertTrue(got_text.wait(2))
            service._on_hotkey_release()

        self.assertTrue(shown[0].startswith("heard"))  # type: ignore[union-attr]
        self.assertIsNone(shown[-1])
        self.assertIsNone(service._preview_thread)
        # Release no longer waits for the preview; it closes its stream itself.
        deadline = time.monotonic() + 2
        while not transcriber.stream.closed and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(transcriber.stream.closed)
        self.assertIsNone(shown[-1])
        service.stop()

    def test_release_does_not_wait_for_a_preview_step_in_flight(self) -> None:
        feeding = threading.Event()
        finish_feed = threading.Event()

        class SlowStream:
            def feed(self, audio: np.ndarray) -> str:
                feeding.set()
                finish_feed.wait(5)
                return "partial"

            def close(self) -> None:
                pass

        transcriber = FakeTranscriber()
        transcriber.open_preview = lambda: SlowStream()  # type: ignore[attr-defined]
        recorder = LoudRecorder(duration=1.0)
        recorder.audio_since = lambda offset: (np.ones(800, dtype=np.float32), offset + 800)  # type: ignore[attr-defined]
        injector = FakeInjector()
        service = DictateService(
            AppConfig(mode="hold", sounds=False, live_preview=True, vad_auto_stop=False),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
        )
        shown: list[str | None] = []
        service.set_preview_callback(shown.append)

        with mock.patch("dictate.service.PREVIEW_INTERVAL_SECONDS", 0.001):
            service._on_hotkey_press()
            self.assertTrue(feeding.wait(2))
            started = time.monotonic()
            service._on_hotkey_release()
            release_took = time.monotonic() - started
            self.assertEqual(shown[-1:], [None])  # panel hidden at release
            finish_feed.set()
            service.stop()

        self.assertLess(release_took, 0.5)
        self.assertEqual(shown[-1], None)  # the late "partial" never stays visible

    def test_preview_skips_while_final_transcription_runs(self) -> None:
        class Stream:
            def __init__(self) -> None:
                self.calls = 0

            def feed(self, audio: np.ndarray) -> str:
                self.calls += 1
                return "x"

            def close(self) -> None:
                pass

        stream = Stream()
        transcriber = FakeTranscriber()
        transcriber.open_preview = lambda: stream  # type: ignore[attr-defined]
        recorder = LoudRecorder(duration=1.0)
        recorder.audio_since = lambda offset: (np.ones(10, dtype=np.float32), offset + 10)  # type: ignore[attr-defined]
        service = DictateService(
            AppConfig(sounds=False, live_preview=True),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        stop_event = threading.Event()
        service._transcribing.acquire()
        try:
            with mock.patch("dictate.service.PREVIEW_INTERVAL_SECONDS", 0.001):
                worker = threading.Thread(target=service._preview_loop, args=(stop_event,))
                worker.start()
                stop_event.wait(0.05)
                stop_event.set()
                worker.join(2)
        finally:
            service._transcribing.release()

        self.assertEqual(stream.calls, 0)

    def test_preview_disabled_or_unsupported_starts_no_thread(self) -> None:
        service = DictateService(
            AppConfig(sounds=False, live_preview=True, vad_auto_stop=False),
            recorder=LoudRecorder(duration=1.0),  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]  # no open_preview
            injector=FakeInjector(),
        )

        service._on_hotkey_press()

        self.assertIsNone(service._preview_thread)
        self.assertEqual(service.input_level(), 0.0)
        service.stop()

    def test_quiet_keyboard_with_granted_permission_does_not_warn(self) -> None:
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        with (
            mock.patch("dictate.permissions.input_monitoring_state", return_value="granted"),
            self.assertNoLogs(level="WARNING"),
        ):
            service._warn_input_monitoring()
        with (
            mock.patch("dictate.permissions.input_monitoring_state", return_value="denied"),
            self.assertLogs(level="WARNING"),
        ):
            service._warn_input_monitoring()

    def test_latency_is_persisted_after_the_model_lock_is_released(self) -> None:
        held: list[bool] = []

        class LockCheckingHistory:
            def add(self, _sample: object) -> None:
                held.append(service._transcribing.locked())

        service = DictateService(
            AppConfig(sounds=False),
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
            latency_history=LockCheckingHistory(),  # type: ignore[arg-type]
        )

        service._transcribe_and_inject(_recording())

        self.assertEqual(held, [False])

    def test_silent_press_skips_the_model(self) -> None:
        transcriber = FakeTranscriber()
        injector = FakeInjector()
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
        )

        service._transcribe_and_inject(_recording(np.zeros(16_000, dtype=np.float32)))

        self.assertEqual(transcriber.calls, 0)
        self.assertEqual(injector.injected, [])
        self.assertEqual(service.latency_history.samples(), ())

    def test_quiet_audio_with_speech_frames_still_reaches_the_model(self) -> None:
        # Mostly silent (average below threshold) but with half a second of
        # clear speech: the model must run, as before.
        audio = np.zeros(16_000 * 10, dtype=np.float32)
        audio[:8_000] = 0.02
        transcriber = FakeTranscriber()
        service = DictateService(
            AppConfig(sounds=False, silence_rms_threshold=0.002, vad_min_speech_seconds=0.25),
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        self.assertLessEqual(_recording(audio).rms, 0.002 * 4)

        service._transcribe_and_inject(_recording(audio))

        self.assertEqual(transcriber.calls, 1)

    def test_stop_flushes_background_latency_writes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            service = DictateService(
                AppConfig(sounds=False),
                recorder=FakeRecorder(),  # type: ignore[arg-type]
                transcriber=FakeTranscriber(),  # type: ignore[arg-type]
                injector=FakeInjector(),
                latency_history=LatencyHistory(storage_path=path, background=True),
            )

            service._transcribe_and_inject(_recording())
            service.stop()

            restored = LatencyHistory(storage_path=path)
            self.assertEqual(len(restored.samples()), 1)
            self.assertGreaterEqual(restored.samples()[0].queue_ms, 0.0)

    def test_start_cue_plays_before_microphone_opens(self) -> None:
        events: list[str] = []

        class OrderedRecorder(FakeRecorder):
            def start(self) -> None:
                events.append("mic")
                super().start()

        service = DictateService(
            AppConfig(mode="hold", sounds=True),
            recorder=OrderedRecorder(),  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        service._play_sound = lambda path: events.append(Path(path).stem)  # type: ignore[method-assign]

        service._on_hotkey_press()

        self.assertEqual(events, ["Tink", "mic"])
        service.stop()

    def test_max_recording_time_stops_active_recording(self) -> None:
        recorder = FakeRecorder(duration=0.4)
        service = DictateService(
            AppConfig(sounds=False, min_recording_ms=1_000),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        service._on_hotkey_press()
        service._on_max_recording_time()

        self.assertEqual(recorder.stops, 1)

    def test_successful_transcript_is_added_to_history(self) -> None:
        history = TranscriptHistory(max_size=5)
        injector = FakeInjector()
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=injector,
            history=history,
        )
        now = time.monotonic()
        recording = Recording(
            audio=np.ones(160, dtype=np.float32),
            sample_rate=16_000,
            started_at=now - 1,
            stopped_at=now,
        )

        service._transcribe_and_inject(recording)

        self.assertEqual(injector.injected, ["hello"])
        self.assertEqual([entry.text for entry in history.entries()], ["hello"])
        self.assertEqual(len(service.latency_history.samples()), 1)

        service.clear_performance_data()

        self.assertEqual(service.latency_history.samples(), ())

    def test_transcript_rules_are_applied_before_paste_and_history(self) -> None:
        history = TranscriptHistory(max_size=5)
        injector = FakeInjector()
        transcriber = FakeTranscriber()
        transcriber.transcribe = lambda _audio: "run cube control"
        service = DictateService(
            AppConfig(
                sounds=False,
                replacement_rules=(PhraseRule("cube control", "kubectl"),),
            ),
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
            history=history,
        )
        now = time.monotonic()
        recording = Recording(
            audio=np.ones(160, dtype=np.float32),
            sample_rate=16_000,
            started_at=now - 1,
            stopped_at=now,
        )

        service._transcribe_and_inject(recording)

        self.assertEqual(injector.injected, ["run kubectl"])
        self.assertEqual([entry.text for entry in history.entries()], ["run kubectl"])
        self.assertEqual(len(service.latency_history.samples()), 1)

    def test_vad_auto_stop_stops_toggle_recording(self) -> None:
        recorder = FakeRecorder(duration=2.0)
        fake_vad = FakeVadAutoStop()
        service = DictateService(
            AppConfig(
                mode="toggle",
                sounds=False,
                min_recording_ms=1_000,
                vad_poll_seconds=0.01,
            ),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
            vad_auto_stop=fake_vad,  # type: ignore[arg-type]
        )

        stopped = threading.Event()
        original_stop = recorder.stop

        def stop() -> Recording:
            recording = original_stop()
            stopped.set()
            return recording

        recorder.stop = stop  # type: ignore[method-assign]

        service._on_hotkey_press()
        self.assertTrue(stopped.wait(2))
        service._stop_vad_monitor()

        self.assertEqual(recorder.stops, 1)
        self.assertGreaterEqual(fake_vad.calls, 1)

    def test_dictation_during_model_load_runs_once_the_model_is_ready(self) -> None:
        loading = threading.Event()
        finish_load = threading.Event()

        class SlowLoad(FakeTranscriber):
            def load(self) -> None:
                loading.set()
                finish_load.wait(5)
                super().load()

        transcriber = SlowLoad()
        injector = FakeInjector()
        service = DictateService(
            AppConfig(mode="hold", sounds=False, vad_auto_stop=False),
            recorder=LoudRecorder(duration=1.0),  # type: ignore[arg-type]
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
        )
        statuses: list[str] = []
        service.set_status_callback(statuses.append)
        results: list[bool] = []

        with mock.patch("dictate.service.HotkeyListener") as listener_class:
            starter = threading.Thread(target=lambda: results.append(service.start()))
            starter.start()
            self.assertTrue(loading.wait(2))
            listener_class.return_value.start.assert_called_once_with()  # already listening

            service._on_hotkey_press()
            service._on_hotkey_release()
            time.sleep(0.05)
            self.assertEqual(injector.injected, [])  # waits for the model
            self.assertEqual(transcriber.calls, 0)

            finish_load.set()
            starter.join(2)
            deadline = time.monotonic() + 2
            while not injector.injected and time.monotonic() < deadline:
                time.sleep(0.005)

        self.assertEqual(results, [True])
        self.assertEqual(injector.injected, ["hello"])
        self.assertLess(statuses.index("loading"), statuses.index("recording"))
        self.assertEqual(service.status, "idle")
        service.stop()

    def test_cancel_during_model_load_returns_to_loading(self) -> None:
        finish_load = threading.Event()

        class SlowLoad(FakeTranscriber):
            def load(self) -> None:
                finish_load.wait(5)

        service = DictateService(
            AppConfig(mode="toggle", sounds=False, vad_auto_stop=False),
            recorder=LoudRecorder(duration=1.0),  # type: ignore[arg-type]
            transcriber=SlowLoad(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        with mock.patch("dictate.service.HotkeyListener"):
            starter = threading.Thread(target=service.start)
            starter.start()
            deadline = time.monotonic() + 2
            while service._listener is None and time.monotonic() < deadline:
                time.sleep(0.005)

            service._on_hotkey_press()
            service._cancel_recording()
            self.assertEqual(service.status, "loading")

            finish_load.set()
            starter.join(2)
        self.assertEqual(service.status, "idle")
        service.stop()

    def test_start_reports_missing_model(self) -> None:
        class MissingModel(FakeTranscriber):
            def load(self) -> None:
                raise ModelUnavailableError("model not cached")

        service = DictateService(
            AppConfig(sounds=False),
            transcriber=MissingModel(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        with (
            mock.patch("dictate.service.HotkeyListener"),
            self.assertLogs(level="ERROR"),
        ):
            self.assertFalse(service.start())

        self.assertEqual(service.status, "error")
        self.assertEqual(service.last_error, "model not cached")
        service.stop()

    def test_start_reports_unexpected_model_failure(self) -> None:
        class BrokenModel(FakeTranscriber):
            def load(self) -> None:
                raise RuntimeError("metal unavailable")

        service = DictateService(
            AppConfig(sounds=False),
            transcriber=BrokenModel(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        with (
            mock.patch("dictate.service.HotkeyListener"),
            self.assertLogs(level="ERROR"),
        ):
            self.assertFalse(service.start())

        self.assertIn("metal unavailable", service.last_error or "")
        service.stop()

    def test_start_reports_hotkey_listener_failure(self) -> None:
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        listener = mock.Mock()
        listener.return_value.start.side_effect = RuntimeError("input monitoring denied")

        with (
            mock.patch("dictate.service.HotkeyListener", listener),
            self.assertLogs(level="ERROR"),
        ):
            self.assertFalse(service.start())

        self.assertEqual(service.status, "error")
        self.assertIn("global hotkey", service.last_error or "")

    def test_microphone_open_failure_sets_error(self) -> None:
        class DeniedRecorder(FakeRecorder):
            def start(self) -> None:
                raise AudioCaptureError("Could not open the microphone input.")

        service = DictateService(
            AppConfig(sounds=False),
            recorder=DeniedRecorder(),  # type: ignore[arg-type]
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        with self.assertLogs(level="ERROR"):
            service._on_hotkey_press()

        self.assertEqual(service.status, "error")
        self.assertIn("microphone", service.last_error or "")
        self.assertIsNone(service._max_timer)

    def test_microphone_close_failure_sets_error_without_transcribing(self) -> None:
        class FailingStop(LoudRecorder):
            def stop(self) -> Recording:
                self.is_recording = False
                raise RuntimeError("device vanished")

        transcriber = FakeTranscriber()
        service = DictateService(
            AppConfig(mode="hold", sounds=False),
            recorder=FailingStop(duration=1.0),  # type: ignore[arg-type]
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        service._on_hotkey_press()

        with self.assertLogs(level="ERROR"):
            service._on_hotkey_release()

        self.assertEqual(service.status, "error")
        self.assertIn("device vanished", service.last_error or "")
        self.assertIsNone(service._worker)
        self.assertEqual(transcriber.calls, 0)

    def test_transcription_failure_sets_error(self) -> None:
        class Failing(FakeTranscriber):
            def transcribe(self, audio: np.ndarray) -> str:
                raise RuntimeError("decoder crashed")

        injector = FakeInjector()
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=Failing(),  # type: ignore[arg-type]
            injector=injector,
        )

        with self.assertLogs(level="ERROR"):
            service._transcribe_and_inject(_recording())

        self.assertEqual(service.status, "error")
        self.assertIn("decoder crashed", service.last_error or "")
        self.assertEqual(injector.injected, [])

    def test_status_callback_failure_does_not_escape_worker_boundary(self) -> None:
        service = DictateService(
            AppConfig(sounds=False),
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )
        service._status_callback = lambda _status: (_ for _ in ()).throw(
            RuntimeError("render failed")
        )

        with self.assertLogs(level="ERROR") as captured:
            service._set_status("recording")

        self.assertEqual(service.status, "recording")
        self.assertIn("render failed", "\n".join(captured.output))

    def test_stop_contains_native_cleanup_failures(self) -> None:
        class FailingRecorder(FakeRecorder):
            def stop(self) -> Recording:
                self.is_recording = False
                raise RuntimeError("audio device vanished")

        class FailingTranscriber(FakeTranscriber):
            def close(self) -> None:
                raise RuntimeError("model close failed")

        recorder = FailingRecorder()
        recorder.is_recording = True
        service = DictateService(
            AppConfig(sounds=False),
            recorder=recorder,  # type: ignore[arg-type]
            transcriber=FailingTranscriber(),  # type: ignore[arg-type]
            injector=FakeInjector(),
        )

        with self.assertLogs(level="WARNING") as captured:
            service.stop()

        self.assertEqual(service.status, "stopped")
        messages = "\n".join(captured.output)
        self.assertIn("audio device vanished", messages)
        self.assertIn("model close failed", messages)


if __name__ == "__main__":
    unittest.main()


class AppProfileServiceTests(unittest.TestCase):
    TERMINAL = "com.apple.Terminal"

    def _service(
        self, config: AppConfig, transcript: str = "hello"
    ) -> tuple[DictateService, FakeInjector]:
        transcriber = FakeTranscriber()
        transcriber.transcribe = lambda _audio: transcript  # type: ignore[method-assign]
        injector = FakeInjector()
        service = DictateService(
            config,
            transcriber=transcriber,  # type: ignore[arg-type]
            injector=injector,
        )
        return service, injector

    def test_profile_paste_mode_uses_one_shared_injector_for_that_mode(self) -> None:
        from dictate.config import AppProfile

        config = AppConfig(
            sounds=False,
            app_profiles=(
                AppProfile(self.TERMINAL, paste_mode="keystroke"),
                AppProfile("com.googlecode.iterm2", paste_mode="keystroke"),
            ),
        )
        service, clipboard = self._service(config)
        keystroke = FakeInjector()
        with mock.patch("dictate.service.build_injector", return_value=keystroke) as build:
            service._frontmost_app = lambda: FrontmostApp(1, self.TERMINAL)
            service._transcribe_and_inject(_recording())
            service._frontmost_app = lambda: FrontmostApp(2, "com.googlecode.iterm2")
            service._transcribe_and_inject(_recording())
            service._frontmost_app = lambda: FrontmostApp(3, "com.apple.TextEdit")
            service._transcribe_and_inject(_recording())

        self.assertEqual(build.call_args.kwargs["paste_mode"], "keystroke")
        build.assert_called_once()  # shared by both terminal apps
        self.assertEqual(len(keystroke.injected), 2)
        self.assertEqual(clipboard.injected, ["hello"])

    def test_profile_rules_override_global_and_inline_is_per_app(self) -> None:
        from dictate.config import AppProfile

        config = AppConfig(
            sounds=False,
            replacement_rules=(PhraseRule("get pods", "GLOBAL"),),
            app_profiles=(
                AppProfile(
                    self.TERMINAL,
                    inline_voice_commands=True,
                    replacement_rules=(PhraseRule("get pods", "kubectl get pods"),),
                ),
            ),
        )
        service, injector = self._service(config, "get pods comma now")

        service._frontmost_app = lambda: FrontmostApp(1, self.TERMINAL)
        service._transcribe_and_inject(_recording())
        service._frontmost_app = lambda: FrontmostApp(2, "com.apple.TextEdit")
        service._transcribe_and_inject(_recording())

        self.assertEqual(injector.injected[0], "kubectl get pods, now")
        self.assertEqual(injector.injected[1], "GLOBAL comma now")

    def test_leading_space_modes(self) -> None:
        from dictate.config import AppProfile

        for setting, expected in ((False, "hello"), (True, " hello"), (None, " hello")):
            config = AppConfig(
                sounds=False,
                app_profiles=(AppProfile(self.TERMINAL, add_leading_space=setting),),
            )
            service, injector = self._service(config)
            service._frontmost_app = lambda: FrontmostApp(1, self.TERMINAL)
            with self.subTest(setting=setting):
                service._transcribe_and_inject(_recording())  # first: no space
                service._transcribe_and_inject(_recording())  # consecutive dictation
                self.assertEqual(injector.injected[1], expected)
                if setting is True:
                    self.assertEqual(injector.injected[0], " hello")

    def test_reconfigure_drops_cached_profile_components(self) -> None:
        from dictate.config import AppProfile

        profile = AppProfile(self.TERMINAL, replacement_rules=(PhraseRule("hello", "one"),))
        service, injector = self._service(AppConfig(sounds=False, app_profiles=(profile,)))
        service._frontmost_app = lambda: FrontmostApp(1, self.TERMINAL)
        service._transcribe_and_inject(_recording())

        changed = AppProfile(self.TERMINAL, replacement_rules=(PhraseRule("hello", "two"),))
        service.reconfigure(AppConfig(sounds=False, app_profiles=(changed,)))
        service._last_insertion = None
        service._transcribe_and_inject(_recording())

        self.assertEqual(injector.injected, ["one", "two"])

    def test_bundle_ids_never_reach_latency_data(self) -> None:
        from dictate.config import AppProfile

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "latency.json"
            transcriber = FakeTranscriber()
            service = DictateService(
                AppConfig(
                    sounds=False, app_profiles=(AppProfile(self.TERMINAL, add_leading_space=False),)
                ),
                transcriber=transcriber,  # type: ignore[arg-type]
                injector=FakeInjector(),
                latency_history=LatencyHistory(storage_path=path),
            )
            service._frontmost_app = lambda: FrontmostApp(1, self.TERMINAL)
            service._transcribe_and_inject(_recording())

            data = path.read_text(encoding="utf-8")
        self.assertNotIn("Terminal", data)
        self.assertNotIn("apple", data)


class SingleLookupTests(unittest.TestCase):
    def test_clipboard_injector_gets_the_jobs_app_lookup(self) -> None:
        from dictate.injector import ClipboardInjector

        injector = mock.Mock(spec=ClipboardInjector)
        lookups: list[int] = []

        def lookup() -> FrontmostApp:
            lookups.append(1)
            return FrontmostApp(7, "com.microsoft.rdc.macos")

        service = DictateService(
            AppConfig(sounds=False),
            transcriber=FakeTranscriber(),  # type: ignore[arg-type]
            injector=injector,
        )
        service._frontmost_app = lookup

        service._transcribe_and_inject(_recording())

        self.assertEqual(lookups, [1])  # one lookup for the whole job
        injector.inject.assert_called_once_with("hello", slow_app=True)
