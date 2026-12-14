from __future__ import annotations

import functools
import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pynput import keyboard

Callback = Callable[[], None]
# Press/release callbacks get the time.monotonic() at which the key event
# arrived, so work queued ahead of them cannot distort how long a key was held.
TimedCallback = Callable[[float], None]
# Key-repeat presses arrive every ~30-80 ms while a key is held. A fresh press
# after a longer gap means the release was never delivered (sleep, Secure Input
# in a password field, a crashed event tap), so the listener recovers instead of
# ignoring the hotkey forever.
MISSED_RELEASE_GAP_SECONDS = 1.0
ESCAPE_KEY_CODE = 53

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
    on_press: TimedCallback
    on_release: TimedCallback
    on_no_events: Callback | None = None
    on_cancel: Callback | None = None
    # True while Esc should be swallowed (a recording is in progress).
    should_swallow_escape: Callable[[], bool] | None = None


class HotkeyListener:
    """Report presses and releases of one configured key, plus Esc to cancel."""

    def __init__(
        self,
        callbacks: HotkeyCallbacks,
        *,
        hotkey: str = "right_option",
        no_events_warning_seconds: float = 10.0,
        can_intercept: Callable[[], bool] | None = None,
        dispatch_in_thread: bool = False,
    ) -> None:
        if hotkey not in HOTKEYS:
            raise ValueError(f"Unsupported hotkey: {hotkey}")
        self.callbacks = callbacks
        self.key = HOTKEYS[hotkey][0]
        self.no_events_warning_seconds = no_events_warning_seconds
        self._can_intercept = can_intercept
        # pynput delivers on_press before the intercept hook, and on_press cancels
        # the recording, so the swallow decision is taken first and remembered.
        self._swallowing_escape = False
        self._listener: keyboard.Listener | None = None
        self._warning_timer: threading.Timer | None = None
        self._pressed = False
        self._last_key_event_at = 0.0
        self._saw_event = threading.Event()
        # pynput runs callbacks inside the macOS event tap: every keystroke in
        # the system waits for them, and a slow one can get the tap disabled.
        # With dispatch_in_thread the tap only enqueues; one thread runs the
        # callbacks in arrival order.
        self._dispatch_in_thread = dispatch_in_thread
        self._dispatch_queue: queue.SimpleQueue[_Dispatch | None] = queue.SimpleQueue()
        self._dispatcher: threading.Thread | None = None

    def start(self) -> None:
        if self._dispatch_in_thread and self._dispatcher is None:
            self._dispatcher = threading.Thread(
                target=self._dispatch_loop,
                name="vox-hotkey",
                daemon=True,
            )
            self._dispatcher.start()
        options = {}
        # Swallowing Esc needs an active event tap, which macOS only allows with
        # Accessibility; without it, stay listen-only so the hotkey keeps working.
        if (
            self.callbacks.should_swallow_escape is not None
            and self._can_intercept is not None
            and self._can_intercept()
        ):
            options["darwin_intercept"] = self._intercept
        self._listener = keyboard.Listener(
            on_press=self._handle_press,
            on_release=self._handle_release,
            **options,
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
        dispatcher, self._dispatcher = self._dispatcher, None
        if dispatcher is not None:
            # Events already queued still run, so a release is never lost.
            self._dispatch_queue.put(None)
            if dispatcher is not threading.current_thread():
                dispatcher.join(timeout=5.0)

    def _handle_press(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        self._saw_event.set()
        if key == keyboard.Key.esc and self.callbacks.on_cancel is not None:
            should_swallow = self.callbacks.should_swallow_escape
            # Decided here, synchronously: the intercept hook runs right after.
            self._swallowing_escape = bool(should_swallow and should_swallow())
            self._dispatch("cancel", self.callbacks.on_cancel)
            return
        if key != self.key:
            return
        now = time.monotonic()
        previous, self._last_key_event_at = self._last_key_event_at, now
        if self._pressed:
            if now - previous < MISSED_RELEASE_GAP_SECONDS:
                return  # key repeat while held
            logging.warning("Hotkey release was missed; treating this as a new press.")
            self._dispatch("release", self.callbacks.on_release, now)
        self._pressed = True
        self._dispatch("press", self.callbacks.on_press, now)

    def _handle_release(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        self._saw_event.set()
        if key != self.key or not self._pressed:
            return
        self._pressed = False
        self._dispatch("release", self.callbacks.on_release, time.monotonic())

    def _dispatch(self, name: str, callback: Callable[..., None], *args: float) -> None:
        if self._dispatcher is None:
            self._run_callback(name, callback, *args)
        else:
            self._dispatch_queue.put((name, callback, args))

    def _dispatch_loop(self) -> None:
        while (item := self._dispatch_queue.get()) is not None:
            name, callback, args = item
            self._run_callback(name, callback, *args)

    def _intercept(self, event_type: Any, event: Any) -> Any:
        """Drop Esc key events while recording; pass everything else through."""

        try:
            if not self._swallowing_escape:
                return event  # the common case: no Quartz calls per keystroke
            quartz = _quartz()
            if (
                event_type in (quartz.kCGEventKeyDown, quartz.kCGEventKeyUp)
                and quartz.CGEventGetIntegerValueField(event, quartz.kCGKeyboardEventKeycode)
                == ESCAPE_KEY_CODE
            ):
                if event_type == quartz.kCGEventKeyUp:
                    self._swallowing_escape = False
                return None
        except Exception:  # noqa: BLE001 - never block typing because of a filter bug
            logging.debug("Escape filter failed; passing the event through.", exc_info=True)
        return event

    def _warn_if_no_events(self) -> None:
        if not self._saw_event.is_set() and self.callbacks.on_no_events is not None:
            self._run_callback("no-events warning", self.callbacks.on_no_events)

    @staticmethod
    def _run_callback(name: str, callback: Callable[..., None], *args: float) -> None:
        try:
            callback(*args)
        except Exception:
            # pynput stops dispatching when a callback raises. Keep the listener
            # alive so a transient recording/UI failure cannot strand the app in
            # the recording state.
            logging.exception("Unhandled hotkey %s callback failure", name)


_Dispatch = tuple[str, Callable[..., None], tuple[float, ...]]


@functools.cache
def _quartz() -> Any:
    """Import Quartz once, on first use inside the event tap."""

    import Quartz

    return Quartz
