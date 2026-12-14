from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from pynput import keyboard

from dictate.hotkey import HotkeyCallbacks, HotkeyListener


class HotkeyTests(unittest.TestCase):
    def test_callback_failure_does_not_break_later_hotkey_events(self) -> None:
        releases: list[str] = []

        def fail_press(_at: float) -> None:
            raise RuntimeError("transient press failure")

        listener = HotkeyListener(
            HotkeyCallbacks(
                on_press=fail_press,
                on_release=lambda _at: releases.append("released"),
            )
        )

        with self.assertLogs(level="ERROR") as captured:
            listener._handle_press(keyboard.Key.alt_r)
            listener._handle_release(keyboard.Key.alt_r)

        self.assertEqual(releases, ["released"])
        self.assertIn("transient press failure", "\n".join(captured.output))

    def test_stop_cancels_warning_and_resets_pressed_state(self) -> None:
        listener = HotkeyListener(HotkeyCallbacks(lambda _at: None, lambda _at: None))
        warning_timer = mock.Mock()
        native_listener = mock.Mock()
        listener._warning_timer = warning_timer
        listener._listener = native_listener
        listener._pressed = True

        listener.stop()

        warning_timer.cancel.assert_called_once_with()
        native_listener.stop.assert_called_once_with()
        self.assertFalse(listener._pressed)
        self.assertIsNone(listener._listener)

    def test_configured_key_drives_callbacks_and_others_are_ignored(self) -> None:
        events: list[str] = []
        listener = HotkeyListener(
            HotkeyCallbacks(
                lambda _at: events.append("press"), lambda _at: events.append("release")
            ),
            hotkey="right_command",
        )

        listener._handle_press(keyboard.Key.alt_r)
        listener._handle_press(keyboard.Key.cmd_r)
        listener._handle_press(keyboard.Key.cmd_r)  # repeat while held
        listener._handle_release(keyboard.Key.cmd_r)

        self.assertEqual(events, ["press", "release"])

    def test_escape_invokes_cancel(self) -> None:
        cancels: list[str] = []
        listener = HotkeyListener(
            HotkeyCallbacks(
                lambda _at: None, lambda _at: None, on_cancel=lambda: cancels.append("x")
            )
        )

        listener._handle_press(keyboard.Key.esc)

        self.assertEqual(cancels, ["x"])

    def test_unknown_hotkey_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported hotkey"):
            HotkeyListener(HotkeyCallbacks(lambda _at: None, lambda _at: None), hotkey="caps_lock")

    def test_missed_release_recovers_on_next_press(self) -> None:
        events: list[str] = []
        listener = HotkeyListener(
            HotkeyCallbacks(
                lambda _at: events.append("press"), lambda _at: events.append("release")
            )
        )
        listener._handle_press(keyboard.Key.alt_r)
        listener._handle_press(keyboard.Key.alt_r)  # immediate repeat: ignored
        listener._last_key_event_at -= 5  # the key-up never arrived

        with self.assertLogs(level="WARNING"):
            listener._handle_press(keyboard.Key.alt_r)

        self.assertEqual(events, ["press", "release", "press"])

    def test_escape_is_swallowed_only_when_it_cancelled_a_recording(self) -> None:
        from Quartz import CGEventCreateKeyboardEvent, kCGEventKeyDown, kCGEventKeyUp

        recording = {"active": True}
        listener = HotkeyListener(
            HotkeyCallbacks(
                lambda _at: None,
                lambda _at: None,
                on_cancel=lambda: recording.update(active=False),
                should_swallow_escape=lambda: recording["active"],
            )
        )
        esc_down = CGEventCreateKeyboardEvent(None, 53, True)
        esc_up = CGEventCreateKeyboardEvent(None, 53, False)
        letter = CGEventCreateKeyboardEvent(None, 0, True)

        # pynput order: on_press runs first, then the intercept hook.
        listener._handle_press(keyboard.Key.esc)
        self.assertIsNone(listener._intercept(kCGEventKeyDown, esc_down))
        self.assertIsNone(listener._intercept(kCGEventKeyUp, esc_up))
        self.assertIs(listener._intercept(kCGEventKeyDown, letter), letter)

        listener._handle_press(keyboard.Key.esc)  # idle: Esc reaches the app
        self.assertIs(listener._intercept(kCGEventKeyDown, esc_down), esc_down)

    def test_intercepts_only_when_accessibility_allows_an_active_tap(self) -> None:
        callbacks = HotkeyCallbacks(
            lambda _at: None, lambda _at: None, should_swallow_escape=lambda: True
        )
        for trusted, expect_intercept in ((True, True), (False, False)):
            with (
                self.subTest(trusted=trusted),
                mock.patch("dictate.hotkey.keyboard.Listener") as native,
            ):
                HotkeyListener(callbacks, can_intercept=lambda trusted=trusted: trusted).start()
                self.assertEqual("darwin_intercept" in native.call_args.kwargs, expect_intercept)


class ThreadedDispatchTests(unittest.TestCase):
    def _started(self, callbacks: HotkeyCallbacks) -> HotkeyListener:
        listener = HotkeyListener(callbacks, dispatch_in_thread=True)
        patcher = mock.patch("dictate.hotkey.keyboard.Listener")
        patcher.start()
        self.addCleanup(patcher.stop)
        listener.start()
        self.addCleanup(listener.stop)
        return listener

    def test_slow_callbacks_never_block_the_event_tap(self) -> None:
        release_press = threading.Event()
        events: list[tuple[str, str, float]] = []

        def on_press(at: float) -> None:
            events.append(("press", threading.current_thread().name, at))
            release_press.wait(5)

        def on_release(at: float) -> None:
            events.append(("release", threading.current_thread().name, at))

        listener = self._started(HotkeyCallbacks(on_press, on_release))

        started = time.monotonic()
        listener._handle_press(keyboard.Key.alt_r)
        listener._handle_release(keyboard.Key.alt_r)
        tap_time = time.monotonic() - started
        time.sleep(0.1)  # the press handler is now busy
        release_press.set()
        listener.stop()

        self.assertLess(tap_time, 0.05)
        self.assertEqual([name for name, _, _ in events], ["press", "release"])
        self.assertEqual({thread for _, thread, _ in events}, {"vox-hotkey"})
        # Times are when the keys moved, not when the queue got to them.
        press_at, release_at = events[0][2], events[1][2]
        self.assertLess(release_at - press_at, 0.05)

    def test_escape_swallow_is_decided_on_the_tap_thread(self) -> None:
        from Quartz import CGEventCreateKeyboardEvent, kCGEventKeyDown

        gate = threading.Event()
        cancels: list[str] = []

        def on_cancel() -> None:
            gate.wait(5)
            cancels.append("cancel")

        listener = self._started(
            HotkeyCallbacks(
                lambda _at: None,
                lambda _at: None,
                on_cancel=on_cancel,
                should_swallow_escape=lambda: True,
            )
        )
        esc_down = CGEventCreateKeyboardEvent(None, 53, True)

        listener._handle_press(keyboard.Key.esc)

        # The cancel callback has not run yet, but Esc is already swallowed.
        self.assertEqual(cancels, [])
        self.assertIsNone(listener._intercept(kCGEventKeyDown, esc_down))
        gate.set()
        listener.stop()
        self.assertEqual(cancels, ["cancel"])

    def test_stop_runs_events_already_queued(self) -> None:
        gate = threading.Event()
        events: list[str] = []

        def on_press(_at: float) -> None:
            gate.wait(5)
            events.append("press")

        listener = self._started(HotkeyCallbacks(on_press, lambda _at: events.append("release")))
        listener._handle_press(keyboard.Key.alt_r)
        listener._handle_release(keyboard.Key.alt_r)
        gate.set()

        listener.stop()

        self.assertEqual(events, ["press", "release"])
        self.assertIsNone(listener._dispatcher)

    def test_non_escape_keys_pass_without_quartz_lookups(self) -> None:
        listener = HotkeyListener(HotkeyCallbacks(lambda _at: None, lambda _at: None))
        event = object()
        with mock.patch("dictate.hotkey._quartz") as quartz:
            self.assertIs(listener._intercept(10, event), event)
        quartz.assert_not_called()


if __name__ == "__main__":
    unittest.main()
