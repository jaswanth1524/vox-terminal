from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from contextlib import suppress
from typing import TYPE_CHECKING

import rumps
from PyObjCTools import AppHelper

from . import __version__, autostart
from .doctor import check_input_device, permission_target_description
from .history import HistoryEntry, preview
from .hud import PreviewHud, level_bar
from .paths import DEFAULT_PATHS
from .permissions import (
    RELAUNCH_PERMISSIONS,
    PermissionReport,
    check_all,
    newly_granted,
    request,
)

PERMISSION_POLL_SECONDS = 2
PERMISSION_WATCH_SECONDS = 180.0


def download_size_text(config: object) -> str:
    """Download size of the configured model, from the same table the downloader uses."""

    from .model_manager import MODEL_DOWNLOAD_BYTES, describe_size

    model = getattr(config, "selected_model", None)
    size = MODEL_DOWNLOAD_BYTES.get(model) if isinstance(model, str) else None
    return describe_size(size) if size else "a few GB"


def previous_app_bundle_id() -> str | None:
    """Bundle id of the app in front before Settings opens, for app profiles.

    A status-bar menu does not activate Vox Terminal, so the app the user was
    working in is still frontmost when a menu item runs.
    """

    try:
        from AppKit import NSRunningApplication, NSWorkspace

        app = NSWorkspace.sharedWorkspace().frontmostApplication()
        own = NSRunningApplication.currentApplication().bundleIdentifier()
    except Exception:  # noqa: BLE001 - PyObjC boundary
        return None
    bundle_id = app.bundleIdentifier() if app is not None else None
    if not bundle_id or bundle_id == own:
        return None
    return str(bundle_id)


def relaunch_app() -> bool:
    """Reopen the app bundle once this process exits; False outside a bundle."""

    try:
        from Foundation import NSBundle

        bundle = str(NSBundle.mainBundle().bundlePath())
    except Exception:  # noqa: BLE001 - PyObjC bundle lookup
        return False
    if not bundle.endswith(".app"):
        return False
    # Wait for this process to exit first, so two copies never hold the hotkey.
    script = 'while /bin/kill -0 "$1" 2>/dev/null; do /bin/sleep 0.2; done; /usr/bin/open "$2"'
    subprocess.Popen(
        ["/bin/sh", "-c", script, "vox-relaunch", str(os.getpid()), bundle],
        start_new_session=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return True


if TYPE_CHECKING:
    from .config import AppConfig
    from .controller import AppController

QUIT_CLEANUP_TIMEOUT_SECONDS = 3.0
RECENT_TRANSCRIPT_LIMIT = 10
# Let the menu close and focus return to the previous app before pasting.
PASTE_AGAIN_DELAY_SECONDS = 0.3
# Statuses whose failures are about setup rather than a single dictation.
SETUP_STATUSES = {"loading", "checking_model", "model_missing", "downloading_model"}

STATUS_TITLES = {
    "loading": "⏳",
    "checking_model": "⏳",
    "model_missing": "⚠️",
    "downloading_model": "⬇️",
    "warming_model": "⏳",
    "idle": "🎙️",
    "recording": "🔴",
    "transcribing": "⏳",
    "error": "⚠️",
    "stopped": "🎙️",
}

STATUS_LABELS = {
    "loading": "Loading model",
    "checking_model": "Checking model",
    "model_missing": "Model setup required",
    "downloading_model": "Downloading model",
    "warming_model": "Warming model",
    "idle": "Idle",
    "recording": "Recording",
    "transcribing": "Transcribing",
    "error": "Needs attention",
    "stopped": "Stopped",
}


def status_line(status: str, progress: float | None = None) -> str:
    label = STATUS_LABELS.get(status, status)
    if status == "downloading_model" and progress is not None:
        label = f"{label} ({progress:.0%})"
    return f"Status: {label}"


def recent_menu_entries(
    entries: list[HistoryEntry], limit: int = RECENT_TRANSCRIPT_LIMIT
) -> list[tuple[str, str]]:
    """(menu title, full text) pairs for the newest transcripts."""

    return [
        (f"{entry.created_at:%H:%M}  {preview(entry.text)}", entry.text)
        for entry in entries[:limit]
    ]


def notify_instead_of_alert(ready_seen: bool, previous_status: str) -> bool:
    """Dictation-time errors become notifications so no modal steals typing focus."""

    return ready_seen and previous_status not in SETUP_STATUSES


def copy_to_clipboard(text: str) -> None:
    from .injector import SystemPasteboard

    SystemPasteboard().write_text(text, transient=False)


class DictateMenuBar(rumps.App):
    def __init__(self, service: AppController) -> None:
        super().__init__("🎙️", quit_button=None)  # pyright: ignore[reportArgumentType]
        self.service = service
        self._status = "loading"
        self._status_lock = threading.Lock()
        self._model_prompt_shown = False
        self._error_prompt_shown = False
        self._runtime_error: str | None = None
        self._ready_seen = False
        self._previous_status = "loading"
        self.status_item = rumps.MenuItem("Status: Loading model")
        self.copy_last_item = rumps.MenuItem(
            "Copy Last Transcript", callback=self._copy_last_transcript
        )
        self.paste_last_item = rumps.MenuItem(
            "Paste Last Transcript", callback=self._paste_last_transcript
        )
        self.undo_item = rumps.MenuItem("Undo Last Dictation", callback=self._undo_last)
        self.recent_item = rumps.MenuItem("Recent Transcripts")
        self.history_item = rumps.MenuItem("History", callback=self._show_history)
        self.clear_history_item = rumps.MenuItem(
            "Clear History",
            callback=self._clear_history,
        )
        self.performance_item = rumps.MenuItem(
            "Performance Report…", callback=self._show_performance
        )
        self.clear_performance_item = rumps.MenuItem(
            "Reset Performance Data…", callback=self._clear_performance
        )
        self.settings_item = rumps.MenuItem("Settings…", callback=self._show_settings)
        self.diagnostics_item = rumps.MenuItem("Run Diagnostics…", callback=self._show_diagnostics)
        self.permissions_item = rumps.MenuItem("Permissions…", callback=self._show_permissions)
        self.download_item = rumps.MenuItem(
            "Download Speech Model…", callback=self._request_model_download
        )
        self.cancel_download_item = rumps.MenuItem(
            "Cancel Download", callback=self._cancel_download
        )
        self.about_item = rumps.MenuItem("About Vox Terminal", callback=self._show_about)
        self.logs_item = rumps.MenuItem("Open Logs", callback=self._open_logs)
        self.login_item = rumps.MenuItem("Start at Login", callback=self._toggle_login)
        self.quit_item = rumps.MenuItem("Quit", callback=self._quit)
        self.menu = [
            self.status_item,
            None,
            self.copy_last_item,
            self.paste_last_item,
            self.undo_item,
            self.recent_item,
            self.history_item,
            self.clear_history_item,
            None,
            self.performance_item,
            self.clear_performance_item,
            None,
            self.settings_item,
            self.permissions_item,
            self.diagnostics_item,
            self.download_item,
            self.cancel_download_item,
            self.logs_item,
            None,
            self.login_item,
            self.about_item,
            self.quit_item,
        ]
        self._progress_timer = rumps.Timer(self._refresh_progress, 1)
        self._level_timer = rumps.Timer(self._refresh_level, 0.1)
        self._hud: PreviewHud | None = None
        # After "Grant…", watch for the grant so the next step can follow.
        self._permission_timer = rumps.Timer(
            self._check_permission_progress, PERMISSION_POLL_SECONDS
        )
        self._permission_baseline: PermissionReport | None = None
        self._permission_watch_until = 0.0
        self.cancel_download_item.set_callback(None)
        with suppress(Exception):
            autostart.migrate_legacy()
        self._refresh_login_item()

    def set_status(self, status: str) -> None:
        with self._status_lock:
            self._status = status
        AppHelper.callAfter(self._refresh_status, None)

    def run(self, **options: object) -> None:
        if hasattr(self.service, "set_status_callback"):
            self.service.set_status_callback(self.set_status)
        warning = getattr(self.service, "config_warning", None)
        if warning:
            # Deferred until the event loop runs so the alert has an owner.
            AppHelper.callAfter(self._show_config_warning, warning)
        history = getattr(self.service, "history", None)
        if history is not None:
            history.set_listener(lambda: AppHelper.callAfter(self._rebuild_recent))
        AppHelper.callAfter(self._rebuild_recent)
        set_preview = getattr(self.service, "set_preview_callback", None)
        if set_preview is not None:
            set_preview(lambda text: AppHelper.callAfter(self._show_preview, text))
        set_notice = getattr(self.service, "set_notice_callback", None)
        if set_notice is not None:
            set_notice(lambda message: AppHelper.callAfter(self._show_notice, message))
        worker = threading.Thread(target=self._start_service, daemon=True)
        worker.start()
        threading.Thread(target=self._check_permissions_on_launch, daemon=True).start()
        super().run(**options)

    def _check_permissions_on_launch(self) -> None:
        try:
            report = check_all()
        except Exception:
            logging.exception("Permission check failed.")
            return
        if report.missing:
            AppHelper.callAfter(self._show_permissions_report, report, True)

    def _show_config_warning(self, message: str) -> None:
        rumps.alert(title="Vox Terminal Settings Were Reset", message=message)

    def _start_service(self) -> None:
        if not hasattr(self.service, "start"):
            return
        try:
            ok = self.service.start()
        except Exception as exc:  # noqa: BLE001 - UI boundary
            self._record_runtime_error("Could not start Vox Terminal", exc)
            return
        if not ok and getattr(self.service, "status", "error") != "model_missing":
            self.set_status("error")

    def _refresh_status(self, _sender: rumps.Timer) -> None:
        with self._status_lock:
            status = self._status
        previous, self._previous_status = self._previous_status, status
        self.title = STATUS_TITLES.get(status, "🎙️")
        self.status_item.title = status_line(status, self._download_progress())
        downloading = status == "downloading_model"
        if downloading:
            self._progress_timer.start()
        else:
            self._progress_timer.stop()
        # A None callback greys the item out.
        self.download_item.set_callback(None if downloading else self._request_model_download)
        self.cancel_download_item.set_callback(self._cancel_download if downloading else None)
        if status == "recording":
            self._level_timer.start()
        else:
            self._level_timer.stop()
        if status == "model_missing" and not self._model_prompt_shown:
            self._model_prompt_shown = True
            config = getattr(self.service, "config", None)
            engine = getattr(config, "engine", "speech")
            response = rumps.alert(
                title="Set Up Vox Terminal",
                message=(
                    f"The {engine.title()} speech model is not installed. Download it "
                    f"once now ({download_size_text(config)})? Normal dictation stays "
                    "offline afterward. You can also download it later from the menu."
                ),
                ok="Download Model",
                cancel="Later",
            )
            if response == 1:
                threading.Thread(target=self._download_model, daemon=True).start()
        elif status == "error" and not self._error_prompt_shown:
            self._error_prompt_shown = True
            message = (
                self._runtime_error
                or getattr(self.service, "last_error", None)
                or ("Vox Terminal needs attention. Run Diagnostics or open the logs for details.")
            )
            if notify_instead_of_alert(self._ready_seen, previous):
                rumps.notification(
                    title="Vox Terminal",
                    subtitle="Needs attention",
                    message=message,
                )
            else:
                rumps.alert(title="Vox Terminal", message=message)
        elif status == "idle":
            self._ready_seen = True
            self._error_prompt_shown = False
            self._model_prompt_shown = False
            self._runtime_error = None

    def _refresh_login_item(self) -> None:
        # Mixed (-1) marks a login item macOS is still waiting for you to approve.
        if autostart.requires_approval():
            self.login_item.state = -1
        else:
            self.login_item.state = 1 if autostart.is_enabled() else 0

    def _toggle_login(self, _sender: rumps.MenuItem) -> None:
        try:
            if autostart.requires_approval():
                rumps.alert(
                    title="Approve Vox Terminal",
                    message=(
                        "macOS is waiting for you to allow Vox Terminal under "
                        "Login Items. System Settings will open now."
                    ),
                )
                autostart.open_login_items_settings()
                return
            if autostart.is_enabled():
                autostart.disable()
            else:
                autostart.enable()
            self._refresh_login_item()
        except Exception as exc:  # noqa: BLE001 - UI boundary
            rumps.alert(
                title="Vox Terminal",
                message=f"Could not update Start at Login: {exc}",
            )

    def _download_model(self) -> None:
        if hasattr(self.service, "download_and_start"):
            try:
                ok = self.service.download_and_start()
            except Exception as exc:  # noqa: BLE001 - UI boundary
                self._record_runtime_error("Could not set up the speech model", exc)
                return
            if not ok:
                self.set_status("error")

    def _show_settings(self, _sender: rumps.MenuItem) -> None:
        config = getattr(self.service, "config", None)
        if config is None:
            return
        try:
            # Imported on first use: it pulls in numpy and PortAudio, which
            # would otherwise delay the menu-bar icon at launch.
            from .settings import SettingsDialog

            updated = SettingsDialog(config, last_app=previous_app_bundle_id()).run()
        except Exception as exc:  # noqa: BLE001 - UI boundary
            rumps.alert(title="Vox Terminal", message=f"Could not open settings: {exc}")
            return
        if updated is None:
            return
        threading.Thread(
            target=self._apply_settings,
            args=(updated,),
            daemon=True,
        ).start()

    def _apply_settings(self, config: AppConfig) -> None:
        try:
            check = getattr(self.service, "model_available_for", None)
            if check is not None and not check(config):
                # Ask on the main thread; the current settings keep running meanwhile.
                AppHelper.callAfter(self._confirm_model_download, config)
                return
            ok = self.service.apply_config(config)
        except Exception as exc:  # noqa: BLE001 - UI boundary
            # This method runs on a worker. Report through the status callback so
            # the alert is rendered later on the Cocoa main thread.
            self._record_runtime_error("Could not save settings", exc)
            return
        if not ok and getattr(self.service, "status", "error") != "model_missing":
            self.set_status("error")

    def _confirm_model_download(self, config: AppConfig) -> None:
        engine = str(getattr(config, "engine", "speech"))
        response = rumps.alert(
            title="Download Speech Model?",
            message=(
                f"The {engine.title()} model is not installed. Download it once now "
                f"({download_size_text(config)})? Your current settings stay active "
                "until it finishes."
            ),
            ok="Download Model",
            cancel="Keep Current Settings",
        )
        if response == 1:
            threading.Thread(
                target=self._download_and_apply,
                args=(config,),
                daemon=True,
            ).start()

    def _download_and_apply(self, config: AppConfig) -> None:
        try:
            ok = self.service.download_and_apply(config)
        except Exception as exc:  # noqa: BLE001 - UI boundary
            self._record_runtime_error("Could not set up the speech model", exc)
            return
        if not ok and getattr(self.service, "status", "error") not in {"stopped", "idle"}:
            self.set_status("error")

    def _show_diagnostics(self, _sender: rumps.MenuItem) -> None:
        try:
            device_ok, device_message = check_input_device()
            report = check_all()
        except Exception as exc:
            logging.exception("Diagnostics failed: %s", exc)
            rumps.alert(
                title="Vox Terminal Diagnostics",
                message=f"Could not run diagnostics: {exc}",
            )
            return
        device_line = f"{'✓' if device_ok else '⚠︎'} {device_message}"
        message = "\n\n".join([device_line, report.render(permission_target_description())])
        self._show_permissions_report(
            report,
            False,
            title="Vox Terminal Diagnostics",
            message=message,
        )

    def _show_permissions(self, _sender: rumps.MenuItem) -> None:
        self._show_permissions_report(check_all(), False)

    def _show_permissions_report(
        self,
        report: PermissionReport,
        at_launch: bool,
        *,
        title: str | None = None,
        message: str | None = None,
    ) -> None:
        text = message or report.render(permission_target_description())
        if not report.missing:
            rumps.alert(title=title or "Vox Terminal Permissions", message=text)
            return
        first = report.missing[0]
        default_title = (
            "Vox Terminal Needs Permissions" if at_launch else "Vox Terminal Permissions"
        )
        remaining = len(report.missing) - 1
        if remaining:
            text += f"\n\nAfter {first}, Vox Terminal will walk you through the other {remaining}."
        response = rumps.alert(
            title=title or default_title,
            message=text,
            ok=f"Grant {first}…",
            cancel="Later",
        )
        if response == 1:
            request(first)
            self._watch_permissions(report)

    def _watch_permissions(self, baseline: PermissionReport) -> None:
        self._permission_baseline = baseline
        self._permission_watch_until = time.monotonic() + PERMISSION_WATCH_SECONDS
        self._permission_timer.start()

    def _stop_permission_watch(self) -> None:
        self._permission_timer.stop()
        self._permission_baseline = None

    def _check_permission_progress(self, _timer: rumps.Timer) -> None:
        baseline = self._permission_baseline
        if baseline is None:
            self._permission_timer.stop()
            return
        try:
            report = check_all()
        except Exception:  # noqa: BLE001 - UI boundary; stop polling on failure
            logging.debug("Permission recheck failed.", exc_info=True)
            self._stop_permission_watch()
            return
        granted = newly_granted(baseline, report)
        if not granted:
            if time.monotonic() > self._permission_watch_until:
                self._stop_permission_watch()
            return
        self._stop_permission_watch()
        names = ", ".join(granted)
        if any(permission in RELAUNCH_PERMISSIONS for permission in granted):
            follow_up = (
                " The remaining permissions are checked again after it restarts."
                if report.missing
                else ""
            )
            response = rumps.alert(
                title="Relaunch Vox Terminal?",
                message=(
                    f"{names} is now allowed. Vox Terminal needs to relaunch before the "
                    f"hotkey can use it.{follow_up}"
                ),
                ok="Relaunch Now",
                cancel="Later",
            )
            if response == 1:
                if relaunch_app():
                    self._quit(self.quit_item)
                else:
                    rumps.alert(
                        title="Vox Terminal",
                        message="Quit and reopen Vox Terminal to finish setup.",
                    )
        elif report.missing:
            self._show_permissions_report(report, False, title=f"{names} Allowed — Next Step")
        else:
            rumps.notification(
                title="Vox Terminal",
                subtitle="Permissions ready",
                message="Every permission Vox Terminal needs is allowed.",
            )

    def _download_progress(self) -> float | None:
        progress = getattr(self.service, "download_progress", None)
        if progress is None:
            return None
        try:
            return progress()
        except Exception:  # noqa: BLE001 - UI boundary
            logging.debug("Could not read download progress.", exc_info=True)
            return None

    def _refresh_level(self, _timer: rumps.Timer) -> None:
        level = getattr(self.service, "input_level", None)
        if level is None:
            return
        try:
            self.title = STATUS_TITLES["recording"] + level_bar(level())
        except Exception:  # noqa: BLE001 - UI boundary
            logging.debug("Could not read input level.", exc_info=True)

    def _show_notice(self, message: str) -> None:
        try:
            rumps.notification(title="Vox Terminal", subtitle="", message=message)
        except Exception:  # noqa: BLE001 - notifications are best-effort
            logging.info("Notice: %s", message)

    def _show_preview(self, text: str | None) -> None:
        try:
            if text is None:
                if self._hud is not None:
                    self._hud.hide()
                return
            if self._hud is None:
                self._hud = PreviewHud()
            self._hud.show(text)
        except Exception:
            logging.exception("Could not update the live preview.")

    def _refresh_progress(self, _timer: rumps.Timer) -> None:
        with self._status_lock:
            status = self._status
        self.status_item.title = status_line(status, self._download_progress())

    def _request_model_download(self, _sender: rumps.MenuItem) -> None:
        config = getattr(self.service, "config", None)
        check = getattr(self.service, "model_available_for", None)
        if config is not None and check is not None:
            try:
                if check(config):
                    rumps.alert(
                        title="Vox Terminal",
                        message="The selected speech model is already installed.",
                    )
                    return
            except Exception:
                logging.exception("Could not check the speech model.")
        threading.Thread(target=self._download_model, daemon=True).start()

    def _cancel_download(self, _sender: rumps.MenuItem) -> None:
        cancel = getattr(self.service, "cancel_download", None)
        if cancel is not None:
            cancel()

    def _show_about(self, _sender: rumps.MenuItem) -> None:
        rumps.alert(
            title="Vox Terminal",
            message=(f"Version {__version__}\n\nLocal, offline dictation for Apple-Silicon Macs."),
        )

    def _rebuild_recent(self) -> None:
        entries: list[HistoryEntry] = []
        history = getattr(self.service, "history", None)
        if history is not None:
            entries = history.entries()
        if len(self.recent_item):
            self.recent_item.clear()
        recent = recent_menu_entries(entries)
        if not recent:
            self.recent_item["empty"] = rumps.MenuItem("No transcripts yet")
            return
        # rumps keys items by title by default; identical transcripts need unique keys.
        for index, (title, text) in enumerate(recent):
            self.recent_item[f"recent-{index}"] = rumps.MenuItem(
                title, callback=lambda _sender, text=text: self._copy(text)
            )

    def _copy(self, text: str) -> None:
        try:
            copy_to_clipboard(text)
        except Exception as exc:
            logging.exception("Could not copy transcript: %s", exc)
            rumps.alert(title="Vox Terminal", message=f"Could not copy: {exc}")

    def _copy_last_transcript(self, _sender: rumps.MenuItem) -> None:
        text = self._last_transcript()
        if text is None:
            rumps.alert(title="Vox Terminal", message="No transcript history yet.")
            return
        self._copy(text)

    def _paste_last_transcript(self, _sender: rumps.MenuItem) -> None:
        text = self._last_transcript()
        if text is None:
            rumps.alert(title="Vox Terminal", message="No transcript history yet.")
            return
        paste = getattr(self.service, "paste_text", None)
        if paste is None:
            return
        timer = threading.Timer(PASTE_AGAIN_DELAY_SECONDS, paste, args=(text,))
        timer.daemon = True
        timer.start()

    def _undo_last(self, _sender: rumps.MenuItem) -> None:
        undo = getattr(self.service, "undo_last_insertion", None)
        if undo is None:
            return
        # Status-bar menus leave the previous app frontmost; let the menu close first.
        timer = threading.Timer(PASTE_AGAIN_DELAY_SECONDS, undo)
        timer.daemon = True
        timer.start()

    def _last_transcript(self) -> str | None:
        last = getattr(self.service, "last_transcript", None)
        return last() if last is not None else None

    def _open_logs(self, _sender: rumps.MenuItem) -> None:
        try:
            DEFAULT_PATHS.logs.mkdir(parents=True, exist_ok=True)
            subprocess.run(["/usr/bin/open", str(DEFAULT_PATHS.logs)], check=False)
        except OSError as exc:
            logging.exception("Could not open logs: %s", exc)
            rumps.alert(title="Vox Terminal", message=f"Could not open logs: {exc}")

    def _show_history(self, _sender: rumps.MenuItem) -> None:
        text = "No transcript history yet."
        try:
            if hasattr(self.service, "history_text"):
                text = self.service.history_text()
        except Exception as exc:
            logging.exception("Could not read transcript history: %s", exc)
            text = f"Could not read transcript history: {exc}"
        rumps.alert(title="Vox Terminal History", message=text)

    def _clear_history(self, _sender: rumps.MenuItem) -> None:
        try:
            if hasattr(self.service, "clear_history"):
                self.service.clear_history()
        except Exception as exc:
            logging.exception("Could not clear transcript history: %s", exc)
            rumps.alert(title="Vox Terminal", message=f"Could not clear history: {exc}")
            return
        rumps.notification(
            title="Vox Terminal",
            subtitle="History cleared",
            message="Transcript history was cleared.",
        )

    def _show_performance(self, _sender: rumps.MenuItem) -> None:
        text = "No latency samples yet."
        try:
            if hasattr(self.service, "performance_text"):
                text = self.service.performance_text()
        except Exception as exc:
            logging.exception("Could not read performance data: %s", exc)
            text = f"Could not read performance data: {exc}"
        response = rumps.alert(
            title="Vox Terminal Performance",
            message=text,
            ok="Copy Report",
            cancel="Done",
        )
        if response == 1:
            self._copy(text)

    def _clear_performance(self, _sender: rumps.MenuItem) -> None:
        response = rumps.alert(
            title="Reset Performance Data?",
            message=(
                "This removes the saved timing samples used by the Performance Report. "
                "No audio or transcript text is stored."
            ),
            ok="Reset",
            cancel="Cancel",
        )
        if response != 1:
            return
        try:
            if hasattr(self.service, "clear_performance_data"):
                self.service.clear_performance_data()
        except Exception as exc:
            logging.exception("Could not clear performance data: %s", exc)
            rumps.alert(
                title="Vox Terminal",
                message=f"Could not reset performance data: {exc}",
            )
            return
        rumps.notification(
            title="Vox Terminal",
            subtitle="Performance data reset",
            message="Saved latency timings were removed.",
        )

    def _quit(self, _sender: rumps.MenuItem) -> None:
        if hasattr(self.service, "stop"):
            # Cleanup can wait on inference or a model load; never freeze the UI on it.
            worker = threading.Thread(target=self._stop_service_quietly, daemon=True)
            worker.start()
            worker.join(QUIT_CLEANUP_TIMEOUT_SECONDS)
            if worker.is_alive():
                logging.warning(
                    "Cleanup still running after %.0fs; quitting anyway.",
                    QUIT_CLEANUP_TIMEOUT_SECONDS,
                )
        rumps.quit_application()

    def _stop_service_quietly(self) -> None:
        try:
            self.service.stop()
        except Exception as exc:
            # Quitting must still succeed if native audio/model cleanup fails.
            logging.exception("Cleanup during quit failed: %s", exc)

    def _record_runtime_error(self, context: str, exception: Exception) -> None:
        message = f"{context}: {exception}"
        logging.exception(message)
        self._runtime_error = message
        self.set_status("error")
