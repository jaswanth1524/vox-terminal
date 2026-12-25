from __future__ import annotations

import functools
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from Quartz import (
    CGEventCreateKeyboardEvent,
    CGEventKeyboardSetUnicodeString,
    CGEventPost,
    CGEventSetFlags,
    kCGEventFlagMaskCommand,
    kCGHIDEventTap,
)

V_KEY_CODE = 9
DELETE_KEY_CODE = 51
KEY_CODES = {"return": 36, "tab": 48}
# Keys after a paste wait for the target app to read the clipboard first.
KEYS_AFTER_PASTE_SECONDS = 0.05
SLOW_APP_KEYS_AFTER_PASTE_SECONDS = 0.3
# Long Backspace runs pause briefly so slow apps do not drop key events.
BACKSPACE_BATCH = 10
BACKSPACE_BATCH_PAUSE_SECONDS = 0.005
# CGEventKeyboardSetUnicodeString accepts at most 20 UTF-16 code units per event.
MAX_UTF16_UNITS_PER_EVENT = 20
# nspasteboard.org markers that ask clipboard managers not to record an entry.
TRANSIENT_PASTEBOARD_TYPES = (
    "org.nspasteboard.TransientType",
    "org.nspasteboard.ConcealedType",
)
ACCESSIBILITY_REQUIRED_MESSAGE = (
    "Accessibility permission is required to paste. Grant it in System Settings -> "
    "Privacy & Security -> Accessibility; the transcript is kept in History."
)

# One pasteboard item mapped from type identifier to its raw data.
PasteboardSnapshot = tuple[dict[str, Any], ...]


class InjectionError(RuntimeError):
    pass


class TextInjector(Protocol):
    def inject(self, text: str) -> None: ...


class Pasteboard(Protocol):
    def change_count(self) -> int: ...

    def snapshot(self) -> PasteboardSnapshot: ...

    def restore(self, snapshot: PasteboardSnapshot) -> None: ...

    def write_text(self, text: str, *, transient: bool) -> int: ...


def accessibility_trusted() -> bool:
    try:
        from ApplicationServices import AXIsProcessTrusted
    except Exception:  # noqa: BLE001 - PyObjC boundary
        # Without the framework the post itself is the only signal available.
        return True
    return bool(AXIsProcessTrusted())


# Apps that read the pasteboard late: Electron apps (VS Code, Slack, Discord, ...)
# are detected from their bundle; remote-desktop clients forward Cmd-V over the
# network before the remote side reads the clipboard.
SLOW_PASTE_BUNDLE_IDS = frozenset(
    {
        "com.apple.ScreenSharing",
        "com.microsoft.rdc.macos",
        "com.microsoft.rdc.osx.beta",
        "com.p5sys.jump.mac.viewer",
        "com.edovia.screens5",
        "com.teamviewer.TeamViewer",
        "com.realvnc.vncviewer",
        "com.citrix.receiver.icaviewer.mac",
        "com.vmware.horizon",
        "tv.parsec.www",
    }
)
SLOW_PASTE_RESTORE_SECONDS = 1.0


def is_slow_paste_app(bundle_id: str | None, bundle_path: str | None) -> bool:
    if bundle_id in SLOW_PASTE_BUNDLE_IDS:
        return True
    if not bundle_path:
        return False
    return _has_electron_framework(bundle_path)


@functools.lru_cache(maxsize=64)
def _has_electron_framework(bundle_path: str) -> bool:
    return (Path(bundle_path) / "Contents/Frameworks/Electron Framework.framework").exists()


def frontmost_app_is_slow_to_paste() -> bool:
    try:
        from AppKit import NSWorkspace

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
    except Exception:  # noqa: BLE001 - PyObjC boundary
        return False
    if app is None:
        return False
    url = app.bundleURL()
    return is_slow_paste_app(
        str(app.bundleIdentifier() or ""),
        str(url.path()) if url is not None else None,
    )


def build_injector(
    *,
    paste_mode: str,
    restore_clipboard: bool,
    restore_delay_seconds: float = 0.3,
) -> TextInjector:
    if paste_mode == "clipboard":
        return ClipboardInjector(
            restore_clipboard=restore_clipboard,
            restore_delay_seconds=restore_delay_seconds,
        )
    if paste_mode == "keystroke":
        return KeystrokeInjector()
    raise ValueError(f"Unsupported paste_mode: {paste_mode}")


class SystemPasteboard:
    """In-process ``NSPasteboard`` access that preserves every item type."""

    def __init__(self) -> None:
        from AppKit import NSPasteboard

        self._pasteboard = NSPasteboard.generalPasteboard()

    def change_count(self) -> int:
        return int(self._pasteboard.changeCount())

    def snapshot(self) -> PasteboardSnapshot:
        items: list[dict[str, Any]] = []
        for item in self._pasteboard.pasteboardItems() or ():
            data_by_type: dict[str, Any] = {}
            for pasteboard_type in item.types() or ():
                data = item.dataForType_(pasteboard_type)
                if data is not None:
                    data_by_type[str(pasteboard_type)] = data
            if data_by_type:
                items.append(data_by_type)
        return tuple(items)

    def restore(self, snapshot: PasteboardSnapshot) -> None:
        from AppKit import NSPasteboardItem

        self._pasteboard.clearContents()
        if not snapshot:
            return
        restored = []
        for data_by_type in snapshot:
            item = NSPasteboardItem.alloc().init()
            for pasteboard_type, data in data_by_type.items():
                item.setData_forType_(data, pasteboard_type)
            restored.append(item)
        if not self._pasteboard.writeObjects_(restored):
            raise InjectionError("Could not restore the previous clipboard")

    def write_text(self, text: str, *, transient: bool) -> int:
        from AppKit import NSPasteboardTypeString
        from Foundation import NSData

        self._pasteboard.clearContents()
        if not self._pasteboard.setString_forType_(text, NSPasteboardTypeString):
            raise InjectionError("Could not write the transcript to the clipboard")
        if transient:
            for marker in TRANSIENT_PASTEBOARD_TYPES:
                self._pasteboard.setData_forType_(NSData.data(), marker)
        return self.change_count()


@dataclass
class ClipboardInjector:
    restore_clipboard: bool = True
    restore_delay_seconds: float = 0.3
    timer_factory: Callable[[float, Callable[[], None]], Any] = threading.Timer
    pasteboard_factory: Callable[[], Pasteboard] = SystemPasteboard
    trust_check: Callable[[], bool] = accessibility_trusted
    slow_app_check: Callable[[], bool] = frontmost_app_is_slow_to_paste
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _restore_timer: Any | None = field(default=None, init=False)
    _original_clipboard: PasteboardSnapshot | None = field(default=None, init=False)
    _pasteboard: Pasteboard | None = field(default=None, init=False)

    def inject(self, text: str, *, slow_app: bool | None = None) -> None:
        """Paste ``text``; ``slow_app`` skips a second frontmost-app lookup."""

        if not text:
            return
        if not self.trust_check():
            raise InjectionError(ACCESSIBILITY_REQUIRED_MESSAGE)
        if slow_app is None:
            slow_app = self.slow_app_check()

        with self._lock:
            pasteboard = self._get_pasteboard()
            previous = self._prepare_previous_clipboard(pasteboard)
            try:
                written_change = pasteboard.write_text(text, transient=self.restore_clipboard)
                self._paste()
                if self.restore_clipboard:
                    self._schedule_restore(
                        original=previous, written_change=written_change, slow_app=slow_app
                    )
            except Exception as exc:
                if self.restore_clipboard:
                    self._restore_quietly(pasteboard, previous)
                raise InjectionError(f"Could not paste transcript: {exc}") from exc

    def press_keys(self, keys: tuple[str, ...], *, slow_app: bool | None = None) -> None:
        """Press keys after a paste, once the target app has read the clipboard."""

        if not keys:
            return
        delay = KEYS_AFTER_PASTE_SECONDS
        if slow_app if slow_app is not None else self.slow_app_check():
            delay = SLOW_APP_KEYS_AFTER_PASTE_SECONDS
        time.sleep(delay)
        press_keys(keys, trust_check=self.trust_check)

    def _get_pasteboard(self) -> Pasteboard:
        if self._pasteboard is None:
            self._pasteboard = self.pasteboard_factory()
        return self._pasteboard

    def _prepare_previous_clipboard(self, pasteboard: Pasteboard) -> PasteboardSnapshot:
        if self._restore_timer is not None:
            self._restore_timer.cancel()
            self._restore_timer = None
            if self._original_clipboard is not None:
                return self._original_clipboard
        return pasteboard.snapshot()

    def _schedule_restore(
        self, *, original: PasteboardSnapshot, written_change: int, slow_app: bool
    ) -> None:
        self._original_clipboard = original

        def restore() -> None:
            with self._lock:
                try:
                    pasteboard = self._get_pasteboard()
                    # Any later copy by the user bumps the change count; keep it.
                    if pasteboard.change_count() == written_change:
                        pasteboard.restore(original)
                except Exception:
                    logging.exception("Could not restore the previous clipboard.")
                finally:
                    self._restore_timer = None
                    self._original_clipboard = None

        delay = self.restore_delay_seconds
        if slow_app:
            delay = max(delay, SLOW_PASTE_RESTORE_SECONDS)
        timer = self.timer_factory(delay, restore)
        timer.daemon = True
        self._restore_timer = timer
        timer.start()

    def _restore_quietly(self, pasteboard: Pasteboard, snapshot: PasteboardSnapshot) -> None:
        try:
            pasteboard.restore(snapshot)
        except Exception:
            logging.exception("Could not restore the previous clipboard.")

    def _paste(self) -> None:
        key_down = CGEventCreateKeyboardEvent(None, V_KEY_CODE, True)
        key_up = CGEventCreateKeyboardEvent(None, V_KEY_CODE, False)
        if key_down is None or key_up is None:
            raise InjectionError("Quartz could not create keyboard events")
        CGEventSetFlags(key_down, kCGEventFlagMaskCommand)
        CGEventSetFlags(key_up, kCGEventFlagMaskCommand)
        CGEventPost(kCGHIDEventTap, key_down)
        CGEventPost(kCGHIDEventTap, key_up)


def utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def utf16_chunks(text: str, limit: int = MAX_UTF16_UNITS_PER_EVENT) -> Iterator[str]:
    """Split text into event-sized chunks without separating surrogate pairs."""

    chunk: list[str] = []
    units = 0
    for character in text:
        width = utf16_length(character)
        if chunk and units + width > limit:
            yield "".join(chunk)
            chunk = []
            units = 0
        chunk.append(character)
        units += width
    if chunk:
        yield "".join(chunk)


@dataclass
class KeystrokeInjector:
    key_delay_seconds: float = 0.001
    trust_check: Callable[[], bool] = accessibility_trusted

    def inject(self, text: str) -> None:
        if not text:
            return
        if not self.trust_check():
            raise InjectionError(ACCESSIBILITY_REQUIRED_MESSAGE)
        # Build every event before posting any: if Quartz fails, it fails before
        # a single character lands, instead of leaving half a transcript typed.
        # Line breaks and tabs are real Return/Tab keys: some apps ignore them
        # as typed Unicode.
        try:
            events = []
            for part in re.split(r"(\n|\t)", text.replace("\r\n", "\n")):
                if part == "\n":
                    events.append(_key_events(KEY_CODES["return"]))
                elif part == "\t":
                    events.append(_key_events(KEY_CODES["tab"]))
                elif part:
                    events.extend(self._chunk_events(chunk) for chunk in utf16_chunks(part))
        except Exception as exc:
            raise InjectionError(f"Could not type transcript: {exc}") from exc
        for key_down, key_up in events:
            self._post(key_down, key_up)
            if self.key_delay_seconds:
                time.sleep(self.key_delay_seconds)

    def _chunk_events(self, chunk: str) -> tuple[Any, Any]:
        key_down = CGEventCreateKeyboardEvent(None, 0, True)
        key_up = CGEventCreateKeyboardEvent(None, 0, False)
        if key_down is None or key_up is None:
            raise InjectionError("Quartz could not create keyboard events")
        length = utf16_length(chunk)
        CGEventKeyboardSetUnicodeString(key_down, length, chunk)
        CGEventKeyboardSetUnicodeString(key_up, length, chunk)
        return key_down, key_up

    def _post(self, key_down: Any, key_up: Any) -> None:
        CGEventPost(kCGHIDEventTap, key_down)
        CGEventPost(kCGHIDEventTap, key_up)

    def press_keys(self, keys: tuple[str, ...]) -> None:
        press_keys(keys, trust_check=self.trust_check)


def _key_events(key_code: int) -> tuple[Any, Any]:
    key_down = CGEventCreateKeyboardEvent(None, key_code, True)
    key_up = CGEventCreateKeyboardEvent(None, key_code, False)
    if key_down is None or key_up is None:
        raise InjectionError("Quartz could not create keyboard events")
    return key_down, key_up


def press_keys(
    keys: tuple[str, ...],
    *,
    trust_check: Callable[[], bool] = accessibility_trusted,
) -> None:
    """Press named keys (see KEY_CODES) in the focused app, in order."""

    if not keys:
        return
    if not trust_check():
        raise InjectionError(ACCESSIBILITY_REQUIRED_MESSAGE)
    try:
        events = [_key_events(KEY_CODES[key]) for key in keys]
    except KeyError as exc:
        raise InjectionError(f"Unknown key: {exc.args[0]}") from exc
    for key_down, key_up in events:
        CGEventPost(kCGHIDEventTap, key_down)
        CGEventPost(kCGHIDEventTap, key_up)


@dataclass(frozen=True)
class FrontmostApp:
    pid: int
    bundle_id: str | None
    bundle_path: str | None = None

    @property
    def slow_to_paste(self) -> bool:
        return is_slow_paste_app(self.bundle_id, self.bundle_path)


def frontmost_app() -> FrontmostApp | None:
    """The app receiving keystrokes (pid and bundle id), or None when unknown."""

    try:
        from AppKit import NSWorkspace

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
    except Exception:  # noqa: BLE001 - PyObjC boundary
        return None
    if app is None:
        return None
    bundle_id = app.bundleIdentifier()
    url = app.bundleURL()
    return FrontmostApp(
        int(app.processIdentifier()),
        str(bundle_id) if bundle_id else None,
        str(url.path()) if url is not None else None,
    )


def frontmost_pid() -> int | None:
    """Process id of the app receiving keystrokes, or None when unknown."""

    try:
        from AppKit import NSWorkspace

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
    except Exception:  # noqa: BLE001 - PyObjC boundary
        return None
    return int(app.processIdentifier()) if app is not None else None


def delete_backward(count: int, *, trust_check: Callable[[], bool] = accessibility_trusted) -> None:
    """Press Backspace ``count`` times in the focused app."""

    if count <= 0:
        return
    if not trust_check():
        raise InjectionError(ACCESSIBILITY_REQUIRED_MESSAGE)
    for index in range(count):
        key_down, key_up = _key_events(DELETE_KEY_CODE)
        CGEventPost(kCGHIDEventTap, key_down)
        CGEventPost(kCGHIDEventTap, key_up)
        if index % BACKSPACE_BATCH == BACKSPACE_BATCH - 1 and index + 1 < count:
            time.sleep(BACKSPACE_BATCH_PAUSE_SECONDS)
