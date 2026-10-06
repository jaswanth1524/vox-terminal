from __future__ import annotations

import unittest
from unittest import mock

from pynput import keyboard

from dictate.hotkey import HotkeyCallbacks, HotkeyListener


class HotkeyTests(unittest.TestCase):
    def test_callback_failure_does_not_break_later_hotkey_events(self) -> None:
        releases: list[str] = []

        def fail_press() -> None:
            raise RuntimeError("transient press failure")

        listener = HotkeyListener(
            HotkeyCallbacks(
                on_press=fail_press,
                on_release=lambda: releases.append("released"),
            )
        )

        with self.assertLogs(level="ERROR") as captured:
            listener._handle_press(keyboard.Key.alt_r)
            listener._handle_release(keyboard.Key.alt_r)

        self.assertEqual(releases, ["released"])
        self.assertIn("transient press failure", "\n".join(captured.output))

    def test_stop_cancels_warning_and_resets_pressed_state(self) -> None:
        listener = HotkeyListener(HotkeyCallbacks(lambda: None, lambda: None))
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
            HotkeyCallbacks(lambda: events.append("press"), lambda: events.append("release")),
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
            HotkeyCallbacks(lambda: None, lambda: None, on_cancel=lambda: cancels.append("x"))
        )

        listener._handle_press(keyboard.Key.esc)

        self.assertEqual(cancels, ["x"])

    def test_unknown_hotkey_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported hotkey"):
            HotkeyListener(HotkeyCallbacks(lambda: None, lambda: None), hotkey="caps_lock")

    def test_missed_release_recovers_on_next_press(self) -> None:
        events: list[str] = []
        listener = HotkeyListener(
            HotkeyCallbacks(lambda: events.append("press"), lambda: events.append("release"))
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
                lambda: None,
                lambda: None,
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
        callbacks = HotkeyCallbacks(lambda: None, lambda: None, should_swallow_escape=lambda: True)
        for trusted, expect_intercept in ((True, True), (False, False)):
            with (
                self.subTest(trusted=trusted),
                mock.patch("dictate.hotkey.keyboard.Listener") as native,
            ):
                HotkeyListener(callbacks, can_intercept=lambda trusted=trusted: trusted).start()
                self.assertEqual("darwin_intercept" in native.call_args.kwargs, expect_intercept)


if __name__ == "__main__":
    unittest.main()
