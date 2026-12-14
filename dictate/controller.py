from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .config import (
    CONFIG_PATH,
    AppConfig,
    recover_config,
    requires_engine_reload,
    save_config,
)
from .history import TranscriptHistory
from .latency import LatencyHistory
from .model_manager import DownloadCancelledError, ModelManager, ModelState
from .paths import DEFAULT_PATHS
from .status import ServiceStatus

StatusCallback = Callable[[str], None]


class Service(Protocol):
    @property
    def status(self) -> str: ...

    def start(self) -> bool: ...

    def stop(self) -> None: ...

    def set_status_callback(self, callback: StatusCallback | None) -> None: ...

    def history_text(self) -> str: ...

    def clear_history(self) -> None: ...

    def performance_text(self) -> str: ...

    def clear_performance_data(self) -> None: ...


ServiceFactory = Callable[[AppConfig, TranscriptHistory], Service]
ModelManagerFactory = Callable[[str, str, str, Callable[[ModelState], None]], ModelManager]


def _default_service_factory(config: AppConfig, history: TranscriptHistory) -> Service:
    from .service import DictateService

    return DictateService(
        config,
        history=history,
        latency_history=LatencyHistory(
            storage_path=DEFAULT_PATHS.latency_file,
            background=True,
        ),
    )


def _default_model_manager_factory(
    engine: str,
    model: str,
    language: str,
    callback: Callable[[ModelState], None],
) -> ModelManager:
    return ModelManager(
        engine,
        model,
        language,
        callback,
        log_path=DEFAULT_PATHS.logs / "model-download.log",
    )


@dataclass
class AppController:
    """Own model onboarding, service lifecycle, and persisted preferences."""

    config_path: Path = CONFIG_PATH
    service_factory: ServiceFactory = _default_service_factory
    model_manager_factory: ModelManagerFactory = _default_model_manager_factory
    config: AppConfig = field(init=False)
    last_error: str | None = field(default=None, init=False)
    # Set when an unreadable config was replaced by defaults at launch.
    config_warning: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.config, self.config_warning = recover_config(self.config_path)
        self._service: Service | None = None
        self._status = ServiceStatus.STOPPED
        self._status_callback: StatusCallback | None = None
        self._preview_callback: Callable[[str | None], None] | None = None
        self._notice_callback: Callable[[str], None] | None = None
        self._lifecycle_lock = threading.Lock()
        self._download_lock = threading.Lock()
        self._active_download: ModelManager | None = None
        self._stopped = threading.Event()
        # Owned here so transcripts survive service restarts after Settings changes.
        self.history = TranscriptHistory(self.config.history_size)

    @property
    def status(self) -> str:
        return self._status

    def set_status_callback(self, callback: StatusCallback | None) -> None:
        self._status_callback = callback
        if callback is not None:
            callback(self._status)

    def start(self) -> bool:
        """Start only when the configured model is already cached."""

        with self._lifecycle_lock:
            self.last_error = None
            try:
                manager = self._model_manager()
                available = manager.is_available()
            except Exception as exc:  # noqa: BLE001 - lifecycle boundary
                self._fail("Could not check the speech model", exc)
                return False
            if not available:
                return False
            return self._start_service()

    def download_and_start(self) -> bool:
        """Download after explicit user consent, then start offline."""

        return self._download_then(self.config, persist=False)

    def download_and_apply(self, config: AppConfig) -> bool:
        """Download the model a settings change needs, then save and restart."""

        return self._download_then(config, persist=True)

    def model_available_for(self, config: AppConfig) -> bool:
        """Report whether ``config`` can start offline, without changing state."""

        manager = self.model_manager_factory(
            config.engine,
            config.selected_model,
            config.language,
            lambda _state: None,
        )
        return manager.is_available()

    def apply_config(self, config: AppConfig) -> bool:
        """Persist settings and restart, but only once their model is cached.

        A missing model leaves the running service and saved file untouched so
        the user is never stranded on an engine that cannot start.
        """

        with self._lifecycle_lock:
            self.last_error = None
            try:
                available = self.model_available_for(config)
            except Exception as exc:
                self.last_error = f"Could not check the speech model: {exc}"
                logging.exception(self.last_error)
                return False
            if not available:
                self.last_error = (
                    f"The {config.engine} model is not downloaded; settings were not changed."
                )
                return False
            save_config(config, self.config_path)
            previous, self.config = self.config, config
            if previous.history_size != config.history_size:
                self.history.resize(config.history_size)
            service = self._service
            reconfigure = getattr(service, "reconfigure", None)
            if reconfigure is not None and not requires_engine_reload(previous, config):
                try:
                    reconfigure(config)
                    return True
                except Exception:
                    logging.exception("Could not apply settings in place; restarting.")
            return self._start_service()

    def stop(self) -> None:
        self._stopped.set()
        manager = self._active_download
        if manager is not None:
            # Never wait out a multi-minute download while quitting.
            manager.cancel()
        with self._lifecycle_lock:
            self._stop_service()
            self._set_status(ServiceStatus.STOPPED)

    def history_text(self) -> str:
        return self.history.render()

    def clear_history(self) -> None:
        self.history.clear()

    def last_transcript(self) -> str | None:
        entry = self.history.latest()
        return entry.text if entry is not None else None

    def paste_text(self, text: str) -> bool:
        """Paste an earlier transcript into the focused app via the running service."""

        paste = getattr(self._service, "paste_text", None)
        if paste is None:
            return False
        paste(text)
        return True

    def set_preview_callback(self, callback: Callable[[str | None], None] | None) -> None:
        self._preview_callback = callback
        set_preview = getattr(self._service, "set_preview_callback", None)
        if set_preview is not None:
            set_preview(callback)

    def set_notice_callback(self, callback: Callable[[str], None] | None) -> None:
        self._notice_callback = callback
        set_notice = getattr(self._service, "set_notice_callback", None)
        if set_notice is not None:
            set_notice(callback)

    def input_level(self) -> float:
        level = getattr(self._service, "input_level", None)
        return float(level()) if level is not None else 0.0

    def undo_last_insertion(self) -> bool:
        undo = getattr(self._service, "undo_last_insertion", None)
        return bool(undo()) if undo is not None else False

    def download_progress(self) -> float | None:
        manager = self._active_download
        return manager.progress() if manager is not None else None

    def cancel_download(self) -> None:
        manager = self._active_download
        if manager is not None:
            manager.cancel()

    def performance_text(self) -> str:
        if self._service is None:
            return "No latency samples yet."
        return self._service.performance_text()

    def clear_performance_data(self) -> None:
        if self._service is not None:
            self._service.clear_performance_data()

    def _download_then(self, config: AppConfig, *, persist: bool) -> bool:
        with self._download_lock:
            if self._stopped.is_set():
                return False
            self.last_error = None
            manager = self.model_manager_factory(
                config.engine,
                config.selected_model,
                config.language,
                self._set_model_state,
            )
            self._active_download = manager
            try:
                # Deliberately outside the lifecycle lock so stop() stays responsive.
                manager.download()
            except DownloadCancelledError:
                logging.info("Model download cancelled.")
                return False
            except Exception as exc:
                self.last_error = f"Model setup failed: {exc}"
                logging.exception(self.last_error)
                self._set_status(ServiceStatus.ERROR)
                return False
            finally:
                self._active_download = None

        with self._lifecycle_lock:
            if self._stopped.is_set():
                return False
            if not manager.is_available():
                self.last_error = "Model setup finished, but the model is not locally available."
                self._set_status(ServiceStatus.ERROR)
                return False
            if persist:
                save_config(config, self.config_path)
                self.config = config
            return self._start_service()

    def _model_manager(self) -> ModelManager:
        return self.model_manager_factory(
            self.config.engine,
            self.config.selected_model,
            self.config.language,
            self._set_model_state,
        )

    def _start_service(self) -> bool:
        self._stop_service()
        try:
            service = self.service_factory(self.config, self.history)
            service.set_status_callback(self._set_status)
            set_preview = getattr(service, "set_preview_callback", None)
            if set_preview is not None:
                set_preview(self._preview_callback)
            set_notice = getattr(service, "set_notice_callback", None)
            if set_notice is not None:
                set_notice(self._notice_callback)
            self._service = service
            if service.start():
                return True
        except Exception as exc:  # noqa: BLE001 - lifecycle boundary
            self._fail("Vox Terminal could not start", exc)
            self._stop_service()
            return False
        self.last_error = getattr(service, "last_error", None) or "Vox Terminal could not start."
        self._stop_service()
        self._set_status(ServiceStatus.ERROR)
        return False

    def _stop_service(self) -> None:
        service = self._service
        self._service = None
        if service is not None:
            try:
                service.stop()
            except Exception as exc:
                logging.exception("Service cleanup failed: %s", exc)

    def _set_model_state(self, state: ModelState) -> None:
        if state == ModelState.READY:
            return
        self._set_status(str(state))

    def _set_status(self, status: str) -> None:
        self._status = status
        if self._status_callback is not None:
            try:
                self._status_callback(status)
            except Exception:
                logging.exception("Controller status callback failed for state %s", status)

    def _fail(self, context: str, exception: Exception) -> None:
        self.last_error = f"{context}: {exception}"
        logging.exception(self.last_error)
        self._set_status(ServiceStatus.ERROR)
