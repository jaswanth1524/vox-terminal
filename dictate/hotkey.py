from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from pynput import keyboard

Callback = Callable[[], None]
# Key-repeat presses arrive every ~30-80 ms while a key is held. A fresh press
# after a longer gap means the release was never delivered (sleep, Secure Input
# in a password field, a crashed event tap), so the listener recovers instead of
# ignoring the hotkey forever.
MISSED_RELEASE_GAP_SECONDS = 1.0

# Config value -> (pynput key, menu title). Right-hand modifiers and spare
# function keys rarely collide with typing; Right Option does on layouts that
# use it for accented characters, so alternatives matter.
HOTKEYS: dict[str, tuple[keyboard.Key, str]] = {
    "right_option": (keyboard.Key.alt_r, "Right Option"),
    "right_command": (keyboard.Key.cmd_r, "Right Command"),
    "right_control": (keyboard.Key.ctrl_r, "Right Control"),
    "right_shift": (keyboard.Key.shift_r, "Right Shift"),
    "f13": (keyboard.Key.f13, "F13"),
    "f14": (keyboard.Key.f14, "F14"),
    "f15": (keyboard.Key.f15, "F15"),
}


def hotkey_title(name: str) -> str:
    return HOTKEYS[name][1] if name in HOTKEYS else name


@dataclass
class HotkeyCallbacks:
    on_press: Callback
    on_release: Callback
    on_no_events: Callback | None = None
    on_cancel: Callback | None = None


class HotkeyListener:
    """Report presses and releases of one configured key, plus Esc to cancel."""

    def __init__(
        self,
        callbacks: HotkeyCallbacks,
        *,
        hotkey: str = "right_option",
        no_events_warning_seconds: float = 10.0,
    ) -> None:
        if hotkey not in HOTKEYS:
            raise ValueError(f"Unsupported hotkey: {hotkey}")
        self.callbacks = callbacks
        self.key = HOTKEYS[hotkey][0]
        self.no_events_warning_seconds = no_events_warning_seconds
        self._listener: keyboard.Listener | None = None
        self._warning_timer: threading.Timer | None = None
        self._pressed = False
        self._last_key_event_at = 0.0
        self._saw_event = threading.Event()

    def start(self) -> None:
        self._listener = keyboard.Listener(
            on_press=self._handle_press,
            on_release=self._handle_release,
        )
        self._listener.start()
        if self.callbacks.on_no_events is not None:
            self._warning_timer = threading.Timer(
                self.no_events_warning_seconds,
                self._warn_if_no_events,
            )
            self._warning_timer.daemon = True
            self._warning_timer.start()

    def stop(self) -> None:
        if self._warning_timer is not None:
            self._warning_timer.cancel()
            self._warning_timer = None
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
        self._pressed = False

    def _handle_press(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        self._saw_event.set()
        if key == keyboard.Key.esc and self.callbacks.on_cancel is not None:
            self._run_callback("cancel", self.callbacks.on_cancel)
            return
        if key != self.key:
            return
        now = time.monotonic()
        previous, self._last_key_event_at = self._last_key_event_at, now
        if self._pressed:
            if now - previous < MISSED_RELEASE_GAP_SECONDS:
                return  # key repeat while held
            logging.warning("Hotkey release was missed; treating this as a new press.")
            self._run_callback("release", self.callbacks.on_release)
        self._pressed = True
        self._run_callback("press", self.callbacks.on_press)

    def _handle_release(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        self._saw_event.set()
        if key != self.key or not self._pressed:
            return
        self._pressed = False
        self._run_callback("release", self.callbacks.on_release)

    def _warn_if_no_events(self) -> None:
        if not self._saw_event.is_set() and self.callbacks.on_no_events is not None:
            self._run_callback("no-events warning", self.callbacks.on_no_events)

    @staticmethod
    def _run_callback(name: str, callback: Callback) -> None:
        try:
            callback()
        except Exception:
            # pynput stops dispatching when a callback raises. Keep the listener
            # alive so a transient recording/UI failure cannot strand the app in
            # the recording state.
            logging.exception("Unhandled hotkey %s callback failure", name)
