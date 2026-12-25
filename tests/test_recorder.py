from __future__ import annotations

import time
import unittest
from unittest import mock

import numpy as np
import sounddevice as sd

from dictate.recorder import Recorder, input_device_names


class RecorderTests(unittest.TestCase):
    def setUp(self) -> None:
        # The open-stream count is process-global; isolate each test from leftovers.
        patcher = mock.patch("dictate.recorder._open_streams", 0)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_read_new_audio_returns_each_sample_once(self) -> None:
        recorder = Recorder(sample_rate=10, max_seconds=2)
        recorder._recording = True  # as if start() opened the stream
        first = np.arange(4, dtype=np.float32).reshape(-1, 1)
        second = np.arange(4, 7, dtype=np.float32).reshape(-1, 1)

        recorder._callback(first, 4, None, sd.CallbackFlags())
        first_read = recorder.read_new_audio()
        recorder._callback(second, 3, None, sd.CallbackFlags())
        second_read = recorder.read_new_audio()

        np.testing.assert_array_equal(first_read, first[:, 0])
        np.testing.assert_array_equal(second_read, second[:, 0])
        self.assertEqual(recorder.read_new_audio().size, 0)
        np.testing.assert_array_equal(
            recorder.snapshot().audio,
            np.arange(7, dtype=np.float32),
        )

    def test_wait_for_audio_wakes_on_recorded_audio_stop_or_interrupt(self) -> None:
        recorder = Recorder(sample_rate=10, max_seconds=2)
        self.assertFalse(recorder.wait_for_audio(0.01))  # nothing yet: timeout

        recorder._recording = True
        recorder._callback(np.ones((4, 1), dtype=np.float32), 4, None, sd.CallbackFlags())
        self.assertTrue(recorder.wait_for_audio(0.01))
        self.assertFalse(recorder.wait_for_audio(0.01))  # consumed

        recorder.interrupt_wait()
        self.assertTrue(recorder.wait_for_audio(0.01))

        recorder.stop()
        self.assertTrue(recorder.wait_for_audio(0.01))

    def test_preroll_audio_does_not_wake_waiters(self) -> None:
        recorder = Recorder(sample_rate=10, max_seconds=2, preroll_seconds=1)
        recorder._callback(np.ones((4, 1), dtype=np.float32), 4, None, sd.CallbackFlags())
        self.assertFalse(recorder.wait_for_audio(0.01))

    def test_stop_copies_only_recorded_region_and_resets_read_cursor(self) -> None:
        recorder = Recorder(sample_rate=10, max_seconds=2)
        recorder._recording = True  # as if start() opened the stream
        recorder._started_at = time.monotonic() - 0.5
        audio = np.arange(6, dtype=np.float32).reshape(-1, 1)
        recorder._callback(audio, 6, None, sd.CallbackFlags())
        recorder.read_new_audio()

        recording = recorder.stop()
        recorder._buffer[0] = 99.0

        np.testing.assert_array_equal(recording.audio, audio[:, 0])
        self.assertEqual(recorder.read_new_audio().size, 0)
        self.assertEqual(recorder.snapshot().audio.size, 0)

    def test_duration_comes_from_captured_samples_not_wall_time(self) -> None:
        recorder = Recorder(sample_rate=10, max_seconds=2)
        recorder._recording = True  # as if start() opened the stream
        recorder._started_at = time.monotonic() - 30
        recorder._callback(np.zeros((5, 1), dtype=np.float32), 5, None, sd.CallbackFlags())

        recording = recorder.stop()

        self.assertAlmostEqual(recording.duration_seconds, 0.5)
        self.assertGreaterEqual(recording.wall_seconds, 30)

    def test_seconds_since_audio_resets_on_each_callback(self) -> None:
        recorder = Recorder(sample_rate=10, max_seconds=2)
        recorder._recording = True  # as if start() opened the stream
        recorder._last_audio_at = time.monotonic() - 5

        self.assertGreaterEqual(recorder.seconds_since_audio(), 5)
        recorder._callback(np.zeros((2, 1), dtype=np.float32), 2, None, sd.CallbackFlags())
        self.assertLess(recorder.seconds_since_audio(), 1)

    def test_capture_storage_is_preallocated_and_capped(self) -> None:
        recorder = Recorder(sample_rate=10, max_seconds=1)
        recorder._recording = True  # as if start() opened the stream
        buffer_id = id(recorder._buffer)
        oversized = np.arange(15, dtype=np.float32).reshape(-1, 1)

        with self.assertRaises(sd.CallbackStop):
            recorder._callback(oversized, 15, None, sd.CallbackFlags())

        self.assertEqual(id(recorder._buffer), buffer_id)
        self.assertEqual(recorder._buffer.size, 10)
        np.testing.assert_array_equal(
            recorder.snapshot().audio,
            np.arange(10, dtype=np.float32),
        )

    @mock.patch("dictate.recorder.sd.InputStream")
    @mock.patch("dictate.recorder.sd.query_devices")
    def test_start_reuses_fixed_buffer_and_resets_incremental_reads(
        self,
        query_devices: mock.Mock,
        input_stream: mock.Mock,
    ) -> None:
        del query_devices
        stream = input_stream.return_value
        recorder = Recorder(sample_rate=10, max_seconds=1)
        buffer_id = id(recorder._buffer)

        recorder.start()
        recorder._callback(np.ones((3, 1), dtype=np.float32), 3, None, sd.CallbackFlags())
        recorder.read_new_audio()
        recorder.stop()
        recorder.start()
        recorder._callback(np.full((2, 1), 2.0, dtype=np.float32), 2, None, sd.CallbackFlags())

        self.assertEqual(id(recorder._buffer), buffer_id)
        np.testing.assert_array_equal(
            recorder.read_new_audio(),
            np.full(2, 2.0, dtype=np.float32),
        )
        stream.abort.assert_called_once_with()
        stream.stop.assert_not_called()
        stream.start.assert_called()

    def test_named_device_resolves_and_missing_falls_back_to_default(self) -> None:
        devices = [
            {"name": "Speakers", "max_input_channels": 0},
            {"name": "AirPods", "max_input_channels": 1},
        ]
        stream = mock.Mock()
        with (
            mock.patch("dictate.recorder.refresh_devices") as refresh,
            mock.patch("dictate.recorder.sd.query_devices", side_effect=lambda **_k: devices),
            mock.patch("dictate.recorder.sd.InputStream", return_value=stream) as input_stream,
        ):
            recorder = Recorder(device="AirPods")
            recorder.start()
            recorder.stop()
            recorder.device = "USB Mic"
            with self.assertLogs(level="WARNING"):
                recorder.start()
            recorder.stop()

        self.assertEqual(refresh.call_count, 2)
        self.assertEqual(input_stream.call_args_list[0].kwargs["device"], 1)
        self.assertIsNone(input_stream.call_args_list[1].kwargs["device"])

    def test_input_device_names_lists_only_inputs(self) -> None:
        devices = [
            {"name": "Speakers", "max_input_channels": 0},
            {"name": "AirPods", "max_input_channels": 1},
        ]
        with (
            mock.patch("dictate.recorder.refresh_devices"),
            mock.patch("dictate.recorder.sd.query_devices", return_value=devices),
        ):
            self.assertEqual(input_device_names(), ["AirPods"])

    def test_persistent_stream_keeps_preroll_and_stays_open(self) -> None:
        stream = mock.Mock()
        with (
            mock.patch("dictate.recorder.refresh_devices") as refresh,
            mock.patch("dictate.recorder.sd.query_devices"),
            mock.patch("dictate.recorder.sd.InputStream", return_value=stream) as input_stream,
        ):
            recorder = Recorder(
                sample_rate=10,
                max_seconds=2,
                persistent=True,
                preroll_seconds=0.4,
                default_input_name=lambda: None,
            )
            recorder.open()
            flags = sd.CallbackFlags()
            # Idle audio fills the 4-sample ring; only the newest 4 survive.
            recorder._callback(np.arange(1, 4, dtype=np.float32).reshape(-1, 1), 3, None, flags)
            recorder._callback(np.arange(4, 7, dtype=np.float32).reshape(-1, 1), 3, None, flags)
            recorder.start()
            recorder._callback(np.array([[9.0]], dtype=np.float32), 1, None, flags)
            recording = recorder.stop()
            recorder.start()
            second = recorder.stop()
            recorder.close()

        np.testing.assert_array_equal(recording.audio, [3, 4, 5, 6, 9])
        self.assertEqual(second.audio.size, 0)  # pre-roll is consumed once
        input_stream.assert_called_once()  # one stream across both recordings
        self.assertEqual(refresh.call_count, 1)
        stream.abort.assert_called_once_with()
        stream.close.assert_called_once_with()

    def test_persistent_full_buffer_drops_samples_instead_of_stopping_stream(self) -> None:
        recorder = Recorder(sample_rate=10, max_seconds=1, persistent=True)
        recorder._recording = True
        recorder._callback(np.ones((15, 1), dtype=np.float32), 15, None, sd.CallbackFlags())
        recorder._callback(np.ones((5, 1), dtype=np.float32), 5, None, sd.CallbackFlags())

        self.assertEqual(recorder.snapshot().audio.size, 10)

    def test_device_refresh_never_terminates_portaudio_under_an_open_stream(self) -> None:
        with (
            mock.patch("dictate.recorder.sd._terminate") as terminate,
            mock.patch("dictate.recorder.sd._initialize"),
            mock.patch("dictate.recorder.sd.query_devices", return_value=[]),
            mock.patch("dictate.recorder.sd.InputStream"),
        ):
            recorder = Recorder(persistent=True, default_input_name=lambda: None)
            recorder.open()
            terminate.reset_mock()  # the refresh before opening was allowed

            input_device_names()  # what opening Settings does

            terminate.assert_not_called()
            recorder.close()
            input_device_names()
            terminate.assert_called_once_with()

    def test_stale_persistent_stream_is_reopened(self) -> None:
        streams = [mock.Mock(), mock.Mock()]
        with (
            mock.patch("dictate.recorder.refresh_devices"),
            mock.patch("dictate.recorder.sd.query_devices"),
            mock.patch("dictate.recorder.sd.InputStream", side_effect=streams) as input_stream,
        ):
            recorder = Recorder(persistent=True, default_input_name=lambda: None)
            recorder.open()
            recorder._last_audio_at = time.monotonic() - 30  # device went silent

            with self.assertLogs(level="WARNING"):
                recorder.start()
            recorder.stop()
            recorder.close()

        self.assertEqual(input_stream.call_count, 2)
        streams[0].close.assert_called_once_with()

    def test_level_and_audio_since_do_not_move_vad_cursor(self) -> None:
        recorder = Recorder(sample_rate=10, max_seconds=2)
        recorder._recording = True
        recorder._callback(np.full((4, 1), 0.5, dtype=np.float32), 4, None, sd.CallbackFlags())

        audio, end = recorder.audio_since(1)

        np.testing.assert_array_equal(audio, np.full(3, 0.5, dtype=np.float32))
        self.assertEqual(end, 4)
        self.assertAlmostEqual(recorder.level(), 0.5)
        self.assertEqual(recorder.read_new_audio().size, 4)  # VAD still sees everything
        recorder._recording = False
        self.assertEqual(recorder.level(), 0.0)

    def test_kept_open_stream_follows_a_new_default_input(self) -> None:
        streams = [mock.Mock(), mock.Mock()]
        current = {"name": "MacBook Air Microphone"}
        with (
            mock.patch("dictate.recorder.refresh_devices"),
            mock.patch(
                "dictate.recorder.sd.query_devices",
                side_effect=lambda **_k: {"name": current["name"]},
            ),
            mock.patch("dictate.recorder.sd.InputStream", side_effect=streams) as input_stream,
            mock.patch("dictate.recorder.DEFAULT_INPUT_POLL_SECONDS", 0.001),
        ):
            recorder = Recorder(persistent=True, default_input_name=lambda: current["name"])
            recorder.open()
            current["name"] = "AirPods"  # macOS switched the default input
            self.assertTrue(recorder._device_changed.wait(2))

            with self.assertLogs(level="WARNING") as logs:
                recorder.start()
            recorder.stop()
            recorder.close()

        self.assertEqual(input_stream.call_count, 2)
        self.assertIn("switched to a new default input", "\n".join(logs.output))
        self.assertEqual(recorder._opened_device_name, "AirPods")

    def test_named_device_is_not_watched(self) -> None:
        with (
            mock.patch("dictate.recorder.refresh_devices"),
            mock.patch("dictate.recorder.sd.query_devices", return_value=[]),
            mock.patch("dictate.recorder.sd.InputStream"),
        ):
            recorder = Recorder(persistent=True, device="USB Mic", default_input_name=lambda: "x")
            recorder.open()
            self.assertIsNone(recorder._watch_stop)
            recorder.close()


if __name__ == "__main__":
    unittest.main()
