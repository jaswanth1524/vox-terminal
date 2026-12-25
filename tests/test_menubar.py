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


class OnboardingTests(unittest.TestCase):
    def test_download_size_comes_from_the_downloader_table(self) -> None:
        from dictate.config import AppConfig
        from dictate.menubar import download_size_text

        self.assertEqual(download_size_text(AppConfig(engine="parakeet")), "about 2.5 GB")
        self.assertEqual(download_size_text(AppConfig(engine="whisper")), "about 1.6 GB")
        self.assertEqual(download_size_text(SimpleNamespace(selected_model="x/y")), "a few GB")

    def test_relaunch_waits_for_this_process_then_opens_the_bundle(self) -> None:
        import Foundation

        from dictate.menubar import relaunch_app

        bundle = mock.Mock()
        bundle.mainBundle.return_value.bundlePath.return_value = "/Applications/Vox Terminal.app"
        with (
            mock.patch.object(Foundation, "NSBundle", bundle),
            mock.patch("dictate.menubar.subprocess.Popen") as popen,
        ):
            self.assertTrue(relaunch_app())

        argv = popen.call_args.args[0]
        self.assertEqual(argv[:2], ["/bin/sh", "-c"])
        self.assertIn("kill -0", argv[2])
        self.assertEqual(argv[-1], "/Applications/Vox Terminal.app")
        self.assertTrue(popen.call_args.kwargs["start_new_session"])

    def test_relaunch_outside_a_bundle_does_nothing(self) -> None:
        import Foundation

        from dictate.menubar import relaunch_app

        bundle = mock.Mock()
        bundle.mainBundle.return_value.bundlePath.return_value = "/usr/local/bin"
        with (
            mock.patch.object(Foundation, "NSBundle", bundle),
            mock.patch("dictate.menubar.subprocess.Popen") as popen,
        ):
            self.assertFalse(relaunch_app())
        popen.assert_not_called()


class PermissionWalkthroughTests(unittest.TestCase):
    def _menu(self, baseline: object) -> DictateMenuBar:
        menu = DictateMenuBar.__new__(DictateMenuBar)
        menu._permission_timer = mock.Mock()
        menu._permission_baseline = baseline  # type: ignore[assignment]
        menu._permission_watch_until = time.monotonic() + 60
        menu.quit_item = mock.Mock()
        menu._quit = mock.Mock()  # type: ignore[method-assign]
        return menu

    @staticmethod
    def _report(**states: str) -> object:
        from dictate.permissions import Permission, PermissionReport, PermissionState

        names = {
            "mic": Permission.MICROPHONE,
            "ax": Permission.ACCESSIBILITY,
            "im": Permission.INPUT_MONITORING,
        }
        return PermissionReport({names[k]: PermissionState(v) for k, v in states.items()})

    def test_newly_granted_event_tap_permission_offers_relaunch(self) -> None:
        before = self._report(mic="granted", ax="denied", im="denied")
        after = self._report(mic="granted", ax="granted", im="denied")
        menu = self._menu(before)

        with (
            mock.patch("dictate.menubar.check_all", return_value=after),
            mock.patch("dictate.menubar.rumps.alert", return_value=1) as alert,
            mock.patch("dictate.menubar.relaunch_app", return_value=True) as relaunch,
        ):
            menu._check_permission_progress(None)

        self.assertIn("Accessibility is now allowed", alert.call_args.kwargs["message"])
        self.assertIn("checked again after it restarts", alert.call_args.kwargs["message"])
        relaunch.assert_called_once_with()
        menu._quit.assert_called_once_with(menu.quit_item)  # type: ignore[attr-defined]
        menu._permission_timer.stop.assert_called()  # type: ignore[attr-defined]

    def test_microphone_grant_moves_on_to_the_next_permission(self) -> None:
        before = self._report(mic="not determined", ax="denied", im="granted")
        after = self._report(mic="granted", ax="denied", im="granted")
        menu = self._menu(before)
        menu._show_permissions_report = mock.Mock()  # type: ignore[method-assign]

        with mock.patch("dictate.menubar.check_all", return_value=after):
            menu._check_permission_progress(None)

        menu._show_permissions_report.assert_called_once()  # type: ignore[attr-defined]
        self.assertIs(menu._show_permissions_report.call_args.args[0], after)  # type: ignore[attr-defined]
        self.assertIsNone(menu._permission_baseline)

    def test_watch_stops_quietly_after_the_deadline(self) -> None:
        report = self._report(mic="granted", ax="denied", im="granted")
        menu = self._menu(report)
        menu._permission_watch_until = time.monotonic() - 1

        with (
            mock.patch("dictate.menubar.check_all", return_value=report),
            mock.patch("dictate.menubar.rumps.alert") as alert,
        ):
            menu._check_permission_progress(None)

        alert.assert_not_called()
        menu._permission_timer.stop.assert_called_once_with()  # type: ignore[attr-defined]

    def test_grant_click_requests_and_starts_watching(self) -> None:
        report = self._report(mic="granted", ax="denied", im="denied")
        menu = self._menu(None)

        with (
            mock.patch("dictate.menubar.rumps.alert", return_value=1) as alert,
            mock.patch("dictate.menubar.request") as request,
        ):
            menu._show_permissions_report(report, True)  # type: ignore[arg-type]

        self.assertIn("walk you through the other 1", alert.call_args.kwargs["message"])
        request.assert_called_once()
        self.assertIs(menu._permission_baseline, report)
        menu._permission_timer.start.assert_called_once_with()  # type: ignore[attr-defined]


class PreviousAppTests(unittest.TestCase):
    def _lookup(self, frontmost: str | None, own: str) -> str | None:
        import AppKit

        from dictate.menubar import previous_app_bundle_id

        workspace = mock.Mock()
        app = None if frontmost is None else mock.Mock(bundleIdentifier=lambda: frontmost)
        workspace.sharedWorkspace.return_value.frontmostApplication.return_value = app
        running = mock.Mock()
        running.currentApplication.return_value.bundleIdentifier.return_value = own
        with (
            mock.patch.object(AppKit, "NSWorkspace", workspace),
            mock.patch.object(AppKit, "NSRunningApplication", running),
        ):
            return previous_app_bundle_id()

    def test_reports_the_app_the_user_came_from_but_never_itself(self) -> None:
        own = "com.jaswanth.voxterminal"
        self.assertEqual(self._lookup("com.apple.Terminal", own), "com.apple.Terminal")
        self.assertIsNone(self._lookup(own, own))
        self.assertIsNone(self._lookup(None, own))
