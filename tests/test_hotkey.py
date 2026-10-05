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


if __name__ == "__main__":
    unittest.main()
