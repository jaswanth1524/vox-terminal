from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dictate.injector import (
    SLOW_PASTE_RESTORE_SECONDS,
    ClipboardInjector,
    InjectionError,
    KeystrokeInjector,
    PasteboardSnapshot,
    build_injector,
    is_slow_paste_app,
    utf16_chunks,
    utf16_length,
)

TEXT_TYPE = "public.utf8-plain-text"
IMAGE_TYPE = "public.png"


class FakeTimer:
    def __init__(self, _delay: float, callback: object) -> None:
        self.callback = callback
        self.daemon = False
        self.cancelled = False

    def start(self) -> None:
        pass

    def cancel(self) -> None:
        self.cancelled = True

    def fire(self) -> None:
        if not self.cancelled:
            self.callback()


class FakePasteboard:
    def __init__(self, items: PasteboardSnapshot) -> None:
        self.items = items
        self.changes = 0
        self.transient_writes: list[bool] = []
        self.fail_restore = False

    def change_count(self) -> int:
        return self.changes

    def snapshot(self) -> PasteboardSnapshot:
        return tuple(dict(item) for item in self.items)

    def restore(self, snapshot: PasteboardSnapshot) -> None:
        if self.fail_restore:
            raise RuntimeError("restore failed")
        self.items = snapshot
        self.changes += 1

    def write_text(self, text: str, *, transient: bool) -> int:
        self.items = ({TEXT_TYPE: text},)
        self.transient_writes.append(transient)
        self.changes += 1
        return self.changes

    def user_copies(self, text: str) -> None:
        self.items = ({TEXT_TYPE: text},)
        self.changes += 1


class MemoryClipboardInjector(ClipboardInjector):
    def __init__(
        self,
        items: PasteboardSnapshot = ({TEXT_TYPE: "original"},),
        *,
        restore_clipboard: bool = True,
        trusted: bool = True,
    ) -> None:
        self.board = FakePasteboard(items)
        self.slow_app = False
        self.pastes = 0
        self.fail_paste = False
        self.timers: list[FakeTimer] = []
        super().__init__(
            restore_clipboard=restore_clipboard,
            timer_factory=self._timer,
            pasteboard_factory=lambda: self.board,
            trust_check=lambda: trusted,
            slow_app_check=lambda: self.slow_app,
        )

    def _timer(self, delay: float, callback: object) -> FakeTimer:
        timer = FakeTimer(delay, callback)
        self.timers.append(timer)
        return timer

    def _paste(self) -> None:
        if self.fail_paste:
            raise RuntimeError("paste failed")
        self.pastes += 1


class InjectorTests(unittest.TestCase):
    def test_clipboard_restore_runs_after_inject_returns(self) -> None:
        injector = MemoryClipboardInjector()

        injector.inject("transcript")

        self.assertEqual(injector.board.items, ({TEXT_TYPE: "transcript"},))
        self.assertEqual(injector.pastes, 1)
        injector.timers[-1].fire()
        self.assertEqual(injector.board.items, ({TEXT_TYPE: "original"},))

    def test_restore_preserves_non_text_clipboard_items(self) -> None:
        image = {IMAGE_TYPE: b"\x89PNG"}
        injector = MemoryClipboardInjector(items=(image,))

        injector.inject("transcript")
        injector.timers[-1].fire()

        self.assertEqual(injector.board.items, (image,))

    def test_restore_does_not_overwrite_new_user_clipboard(self) -> None:
        injector = MemoryClipboardInjector()
        injector.inject("transcript")
        injector.board.user_copies("transcript")

        injector.timers[-1].fire()

        self.assertEqual(injector.board.items, ({TEXT_TYPE: "transcript"},))

    def test_consecutive_injections_preserve_original_clipboard(self) -> None:
        injector = MemoryClipboardInjector()
        injector.inject("first")
        injector.inject("second")

        injector.timers[-1].fire()

        self.assertEqual(injector.board.items, ({TEXT_TYPE: "original"},))

    def test_transcript_is_marked_transient_only_when_restoring(self) -> None:
        restoring = MemoryClipboardInjector()
        keeping = MemoryClipboardInjector(restore_clipboard=False)

        restoring.inject("transcript")
        keeping.inject("transcript")

        self.assertEqual(restoring.board.transient_writes, [True])
        self.assertEqual(keeping.board.transient_writes, [False])
        self.assertEqual(keeping.timers, [])

    def test_failed_paste_restores_clipboard_and_raises(self) -> None:
        injector = MemoryClipboardInjector()
        injector.fail_paste = True

        with self.assertRaisesRegex(InjectionError, "paste failed"):
            injector.inject("transcript")

        self.assertEqual(injector.board.items, ({TEXT_TYPE: "original"},))

    def test_failed_rollback_keeps_original_paste_error(self) -> None:
        injector = MemoryClipboardInjector()
        injector.fail_paste = True
        injector.board.fail_restore = True

        with (
            self.assertLogs(level="ERROR"),
            self.assertRaisesRegex(InjectionError, "paste failed"),
        ):
            injector.inject("transcript")

    def test_untrusted_process_does_not_touch_clipboard(self) -> None:
        injector = MemoryClipboardInjector(trusted=False)

        with self.assertRaisesRegex(InjectionError, "Accessibility"):
            injector.inject("transcript")

        self.assertEqual(injector.board.changes, 0)
        self.assertEqual(injector.pastes, 0)

    def test_empty_text_is_ignored(self) -> None:
        injector = MemoryClipboardInjector()

        injector.inject("")

        self.assertEqual(injector.board.changes, 0)

    def test_builds_clipboard_injector_by_default(self) -> None:
        injector = build_injector(paste_mode="clipboard", restore_clipboard=True)
        self.assertIsInstance(injector, ClipboardInjector)

    def test_builds_keystroke_injector_for_keystroke_mode(self) -> None:
        injector = build_injector(paste_mode="keystroke", restore_clipboard=True)
        self.assertIsInstance(injector, KeystrokeInjector)

    def test_rejects_unknown_mode(self) -> None:
        with self.assertRaises(ValueError):
            build_injector(paste_mode="invalid", restore_clipboard=True)


class SlowPasteAppTests(unittest.TestCase):
    def test_slow_apps_get_a_longer_restore_delay(self) -> None:
        delays: list[float] = []
        injector = MemoryClipboardInjector()
        injector.timer_factory = lambda delay, callback: (  # type: ignore[method-assign]
            delays.append(delay) or FakeTimer(delay, callback)
        )

        injector.inject("fast app")
        injector.slow_app = True
        injector.inject("electron app")

        self.assertEqual(delays, [0.3, SLOW_PASTE_RESTORE_SECONDS])

    def test_caller_hint_replaces_the_frontmost_app_query(self) -> None:
        delays: list[float] = []
        injector = MemoryClipboardInjector()
        injector.timer_factory = lambda delay, callback: (  # type: ignore[method-assign]
            delays.append(delay) or FakeTimer(delay, callback)
        )
        injector.slow_app_check = mock.Mock(return_value=False)  # type: ignore[method-assign]

        injector.inject("electron app", slow_app=True)
        injector.inject("native app", slow_app=False)

        injector.slow_app_check.assert_not_called()  # type: ignore[attr-defined]
        self.assertEqual(delays, [SLOW_PASTE_RESTORE_SECONDS, 0.3])

    def test_frontmost_app_knows_whether_it_is_slow_to_paste(self) -> None:
        from dictate.injector import FrontmostApp

        self.assertTrue(FrontmostApp(1, "com.microsoft.rdc.macos").slow_to_paste)
        self.assertFalse(FrontmostApp(1, "com.apple.TextEdit", "/nonexistent.app").slow_to_paste)

    def test_detects_electron_bundles_and_remote_desktop_clients(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            electron = Path(temp_dir) / "Code.app"
            (electron / "Contents/Frameworks/Electron Framework.framework").mkdir(parents=True)
            native = Path(temp_dir) / "TextEdit.app"
            native.mkdir()

            self.assertTrue(is_slow_paste_app("com.microsoft.VSCode", str(electron)))
            self.assertFalse(is_slow_paste_app("com.apple.TextEdit", str(native)))
        self.assertTrue(is_slow_paste_app("com.apple.ScreenSharing", None))
        self.assertFalse(is_slow_paste_app(None, None))


class KeystrokeInjectorTests(unittest.TestCase):
    def test_utf16_length_counts_surrogate_pairs(self) -> None:
        self.assertEqual(utf16_length("a"), 1)
        self.assertEqual(utf16_length("é"), 1)
        self.assertEqual(utf16_length("😀"), 2)

    def test_chunks_respect_limit_without_splitting_surrogates(self) -> None:
        text = "a" * 19 + "😀" + "b"

        chunks = list(utf16_chunks(text, limit=20))

        self.assertEqual(chunks, ["a" * 19, "😀b"])
        self.assertEqual("".join(chunks), text)

    def test_types_text_in_event_sized_chunks(self) -> None:
        injector = KeystrokeInjector(key_delay_seconds=0, trust_check=lambda: True)
        posted: list[str] = []

        with (
            mock.patch.object(KeystrokeInjector, "_chunk_events", side_effect=lambda c: (c, c)),
            mock.patch.object(
                KeystrokeInjector, "_post", side_effect=lambda down, _up: posted.append(down)
            ),
        ):
            injector.inject("x" * 45)

        self.assertEqual(posted, ["x" * 20, "x" * 20, "x" * 5])

    def test_event_failure_types_nothing(self) -> None:
        injector = KeystrokeInjector(key_delay_seconds=0, trust_check=lambda: True)
        created: list[str] = []

        def build(chunk: str) -> tuple[str, str]:
            if len(created) == 2:
                raise InjectionError("Quartz could not create keyboard events")
            created.append(chunk)
            return chunk, chunk

        with (
            mock.patch.object(KeystrokeInjector, "_chunk_events", side_effect=build),
            mock.patch.object(KeystrokeInjector, "_post") as post,
            self.assertRaisesRegex(InjectionError, "Could not type transcript"),
        ):
            injector.inject("y" * 60)

        post.assert_not_called()

    def test_untrusted_process_types_nothing(self) -> None:
        injector = KeystrokeInjector(key_delay_seconds=0, trust_check=lambda: False)

        with (
            mock.patch.object(KeystrokeInjector, "_post") as post,
            self.assertRaisesRegex(InjectionError, "Accessibility"),
        ):
            injector.inject("hello")

        post.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class KeyActionTests(unittest.TestCase):
    def test_keystroke_mode_sends_real_return_and_tab_keys(self) -> None:
        from Quartz import CGEventGetIntegerValueField, kCGKeyboardEventKeycode

        injector = KeystrokeInjector(key_delay_seconds=0, trust_check=lambda: True)
        posted: list[object] = []
        with mock.patch.object(
            KeystrokeInjector, "_post", side_effect=lambda down, _up: posted.append(down)
        ):
            injector.inject("a\nb\tc\r\nd")

        codes = [CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode) for event in posted]
        # Typed chunks carry keycode 0; Return is 36 and Tab is 48.
        self.assertEqual(codes, [0, 36, 0, 48, 0, 36, 0])

    def test_press_keys_posts_named_keys_in_order(self) -> None:
        from Quartz import CGEventGetIntegerValueField, kCGKeyboardEventKeycode

        from dictate.injector import press_keys

        posted: list[object] = []
        with mock.patch(
            "dictate.injector.CGEventPost", side_effect=lambda _tap, event: posted.append(event)
        ):
            press_keys(("tab", "return"), trust_check=lambda: True)

        codes = [CGEventGetIntegerValueField(e, kCGKeyboardEventKeycode) for e in posted]
        self.assertEqual(codes, [48, 48, 36, 36])

    def test_press_keys_refuses_without_accessibility_or_for_unknown_keys(self) -> None:
        from dictate.injector import press_keys

        with mock.patch("dictate.injector.CGEventPost") as post:
            with self.assertRaises(InjectionError):
                press_keys(("return",), trust_check=lambda: False)
            with self.assertRaisesRegex(InjectionError, "Unknown key"):
                press_keys(("escape",), trust_check=lambda: True)
        post.assert_not_called()

    def test_clipboard_keys_wait_longer_for_slow_apps(self) -> None:
        from dictate.injector import (
            KEYS_AFTER_PASTE_SECONDS,
            SLOW_APP_KEYS_AFTER_PASTE_SECONDS,
        )

        for slow, expected in (
            (False, KEYS_AFTER_PASTE_SECONDS),
            (True, SLOW_APP_KEYS_AFTER_PASTE_SECONDS),
        ):
            injector = ClipboardInjector(trust_check=lambda: True, slow_app_check=lambda s=slow: s)
            with (
                self.subTest(slow=slow),
                mock.patch("dictate.injector.time.sleep") as sleep,
                mock.patch("dictate.injector.press_keys") as press,
            ):
                injector.press_keys(("return",))
                sleep.assert_called_once_with(expected)
                press.assert_called_once()

    def test_long_backspace_runs_are_paced(self) -> None:
        from dictate.injector import BACKSPACE_BATCH, delete_backward

        with (
            mock.patch("dictate.injector.CGEventPost") as post,
            mock.patch("dictate.injector.time.sleep") as sleep,
        ):
            delete_backward(BACKSPACE_BATCH * 3, trust_check=lambda: True)

        self.assertEqual(post.call_count, BACKSPACE_BATCH * 3 * 2)
        self.assertEqual(sleep.call_count, 2)  # between batches, not after the last
