from __future__ import annotations

import threading
import time
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest import mock

from dictate.history import HistoryEntry
from dictate.menubar import (
    DictateMenuBar,
    notify_instead_of_alert,
    recent_menu_entries,
    status_line,
)


class MissingModelService:
    def __init__(self, status_callback: object) -> None:
        self.status = "idle"
        self._status_callback = status_callback

    def apply_config(self, _config: object) -> bool:
        self.status = "model_missing"
        self._status_callback("model_missing")
        return False


class MenuHarness:
    def __init__(self) -> None:
        self.statuses: list[str] = []
        self.service = MissingModelService(self.set_status)
        self._runtime_error: str | None = None

    def set_status(self, status: str) -> None:
        self.statuses.append(status)

    def _record_runtime_error(self, context: str, exception: Exception) -> None:
        DictateMenuBar._record_runtime_error(self, context, exception)  # type: ignore[arg-type]


class SwitchingService:
    def __init__(self, available: bool) -> None:
        self.available = available
        self.status = "idle"
        self.applied: list[object] = []

    def model_available_for(self, _config: object) -> bool:
        return self.available

    def apply_config(self, config: object) -> bool:
        self.applied.append(config)
        return True


class MenuBarTests(unittest.TestCase):
    @mock.patch("dictate.menubar.AppHelper.callAfter")
    def test_uncached_engine_prompts_before_applying(self, call_after: mock.Mock) -> None:
        menu = MenuHarness()
        menu.service = SwitchingService(available=False)  # type: ignore[assignment]
        menu._confirm_model_download = object()  # type: ignore[attr-defined]
        config = object()

        DictateMenuBar._apply_settings(menu, config)  # type: ignore[arg-type]

        call_after.assert_called_once_with(menu._confirm_model_download, config)  # type: ignore[attr-defined]
        self.assertEqual(menu.service.applied, [])  # type: ignore[attr-defined]

    @mock.patch("dictate.menubar.AppHelper.callAfter")
    def test_cached_engine_applies_directly(self, call_after: mock.Mock) -> None:
        menu = MenuHarness()
        menu.service = SwitchingService(available=True)  # type: ignore[assignment]
        config = object()

        DictateMenuBar._apply_settings(menu, config)  # type: ignore[arg-type]

        call_after.assert_not_called()
        self.assertEqual(menu.service.applied, [config])  # type: ignore[attr-defined]

    @mock.patch("dictate.menubar.rumps.quit_application")
    @mock.patch("dictate.menubar.QUIT_CLEANUP_TIMEOUT_SECONDS", 0.05)
    def test_quit_does_not_wait_for_hung_cleanup(self, quit_application: mock.Mock) -> None:
        release = threading.Event()

        class HungService:
            def stop(self) -> None:
                release.wait(5)

        menu = MenuHarness()
        menu.service = HungService()  # type: ignore[assignment]
        menu._stop_service_quietly = lambda: DictateMenuBar._stop_service_quietly(menu)  # type: ignore[attr-defined]

        started = time.monotonic()
        with self.assertLogs(level="WARNING"):
            DictateMenuBar._quit(menu, None)  # type: ignore[arg-type]
        elapsed = time.monotonic() - started
        release.set()

        self.assertLess(elapsed, 1.0)
        quit_application.assert_called_once()

    def test_uncached_model_selection_preserves_missing_status(self) -> None:
        menu = MenuHarness()

        DictateMenuBar._apply_settings(menu, object())  # type: ignore[arg-type]

        self.assertEqual(menu.statuses, ["model_missing"])

    @mock.patch("dictate.menubar.rumps.alert")
    def test_background_settings_failure_is_deferred_to_status_ui(
        self,
        alert: mock.Mock,
    ) -> None:
        menu = MenuHarness()
        menu.service.apply_config = mock.Mock(side_effect=RuntimeError("disk full"))

        with self.assertLogs(level="ERROR"):
            DictateMenuBar._apply_settings(menu, object())  # type: ignore[arg-type]

        self.assertEqual(menu.statuses, ["error"])
        self.assertIn("disk full", menu._runtime_error or "")
        alert.assert_not_called()

    def test_start_worker_contains_service_exception(self) -> None:
        menu = MenuHarness()
        menu.service.start = mock.Mock(side_effect=RuntimeError("load failed"))  # type: ignore[attr-defined]

        with self.assertLogs(level="ERROR"):
            DictateMenuBar._start_service(menu)  # type: ignore[arg-type]

        self.assertEqual(menu.statuses, ["error"])
        self.assertIn("load failed", menu._runtime_error or "")


class LoginItemTests(unittest.TestCase):
    @mock.patch("dictate.menubar.rumps.alert")
    def test_pending_approval_opens_login_items_instead_of_toggling(self, alert: mock.Mock) -> None:
        menu = SimpleNamespace(login_item=SimpleNamespace(state=0))
        with (
            mock.patch("dictate.menubar.autostart.requires_approval", return_value=True),
            mock.patch("dictate.menubar.autostart.open_login_items_settings") as open_settings,
            mock.patch("dictate.menubar.autostart.enable") as enable,
        ):
            DictateMenuBar._toggle_login(menu, None)  # type: ignore[arg-type]
            DictateMenuBar._refresh_login_item(menu)  # type: ignore[arg-type]

        open_settings.assert_called_once_with()
        enable.assert_not_called()
        alert.assert_called_once()
        self.assertEqual(menu.login_item.state, -1)


class LevelAndPreviewTests(unittest.TestCase):
    def test_level_timer_shows_bar_after_recording_icon(self) -> None:
        menu = SimpleNamespace(service=SimpleNamespace(input_level=lambda: 0.2), title="")

        DictateMenuBar._refresh_level(menu, None)  # type: ignore[arg-type]

        self.assertEqual(menu.title, "🔴█")

    def test_preview_creates_hud_once_then_hides(self) -> None:
        hud = mock.Mock()
        menu = SimpleNamespace(_hud=None)
        with mock.patch("dictate.menubar.PreviewHud", return_value=hud) as hud_type:
            DictateMenuBar._show_preview(menu, "hello")  # type: ignore[arg-type]
            DictateMenuBar._show_preview(menu, "hello there")  # type: ignore[arg-type]
            DictateMenuBar._show_preview(menu, None)  # type: ignore[arg-type]

        hud_type.assert_called_once_with()
        self.assertEqual([c.args[0] for c in hud.show.call_args_list], ["hello", "hello there"])
        hud.hide.assert_called_once_with()

    def test_preview_failure_is_contained(self) -> None:
        menu = SimpleNamespace(_hud=None)
        with (
            mock.patch("dictate.menubar.PreviewHud", side_effect=RuntimeError("no window server")),
            self.assertLogs(level="ERROR"),
        ):
            DictateMenuBar._show_preview(menu, "hello")  # type: ignore[arg-type]


class MenuHelperTests(unittest.TestCase):
    def test_status_line_shows_download_percentage(self) -> None:
        self.assertEqual(status_line("idle"), "Status: Idle")
        self.assertEqual(status_line("downloading_model", 0.42), "Status: Downloading model (42%)")
        self.assertEqual(status_line("downloading_model"), "Status: Downloading model")

    def test_recent_entries_are_newest_first_and_capped(self) -> None:
        entries = [
            HistoryEntry(f"text {index}\nmore", datetime(2026, 1, 1, 9, index))
            for index in range(12)
        ]

        recent = recent_menu_entries(entries, limit=3)

        self.assertEqual(len(recent), 3)
        self.assertEqual(recent[0], ("09:00  text 0 more", "text 0\nmore"))

    def test_dictation_errors_notify_but_setup_errors_alert(self) -> None:
        self.assertTrue(notify_instead_of_alert(True, "transcribing"))
        self.assertFalse(notify_instead_of_alert(False, "transcribing"))
        self.assertFalse(notify_instead_of_alert(True, "downloading_model"))


if __name__ == "__main__":
    unittest.main()
