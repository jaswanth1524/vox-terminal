from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from dictate.config import AppConfig, load_config
from dictate.controller import AppController
from dictate.model_manager import DownloadCancelledError, ModelState


class FakeService:
    def __init__(self, config: AppConfig, *, starts: bool = True) -> None:
        self.config = config
        self.starts = starts
        self.status = "stopped"
        self.stops = 0
        self.performance_clears = 0
        self.callback = None

    def set_status_callback(self, callback: object) -> None:
        self.callback = callback

    def start(self) -> bool:
        if self.starts:
            self.status = "idle"
            if self.callback:
                self.callback("idle")
        return self.starts

    def stop(self) -> None:
        self.stops += 1
        self.status = "stopped"

    def history_text(self) -> str:
        return "history"

    def clear_history(self) -> None:
        pass

    def performance_text(self) -> str:
        return "performance"

    def clear_performance_data(self) -> None:
        self.performance_clears += 1


class FakeModelManager:
    def __init__(self, available: bool, callback: object) -> None:
        self.available = available
        self.callback = callback
        self.downloads = 0
        self.checks = 0

    def is_available(self) -> bool:
        self.checks += 1
        if not self.available:
            self.callback(ModelState.MISSING)
        return self.available

    def download(self) -> None:
        self.downloads += 1
        self.available = True
        self.callback(ModelState.READY)


class ManagersByEngine:
    """Model-manager factory whose availability depends on the engine."""

    def __init__(self, available: dict[str, bool]) -> None:
        self.available = available
        self.managers: list[FakeModelManager] = []

    def __call__(
        self, engine: str, _model: str, _language: str, callback: object
    ) -> FakeModelManager:
        manager = FakeModelManager(self.available[engine], callback)
        self.managers.append(manager)
        return manager


class BlockingDownloadManager(FakeModelManager):
    def __init__(self, callback: object) -> None:
        super().__init__(False, callback)
        self.downloading = threading.Event()
        self.cancelled = threading.Event()

    def download(self) -> None:
        self.downloading.set()
        if self.cancelled.wait(5):
            raise DownloadCancelledError("cancelled")

    def cancel(self) -> None:
        self.cancelled.set()


class ControllerTests(unittest.TestCase):
    def test_switching_to_uncached_engine_keeps_running_settings(self) -> None:
        services: list[FakeService] = []
        managers = ManagersByEngine({"parakeet": True, "whisper": False})
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.toml"
            controller = AppController(
                config_path=path,
                service_factory=lambda config: services.append(FakeService(config)) or services[-1],
                model_manager_factory=managers,
            )
            self.assertTrue(controller.start())

            self.assertFalse(controller.apply_config(AppConfig(engine="whisper")))

            self.assertFalse(path.exists())
            self.assertEqual(controller.config.engine, "parakeet")
            self.assertEqual(len(services), 1)
            self.assertEqual(services[0].stops, 0)
            self.assertEqual(controller.status, "idle")
            self.assertIn("not downloaded", controller.last_error or "")
            self.assertFalse(controller.model_available_for(AppConfig(engine="whisper")))

    def test_download_and_apply_saves_only_after_model_arrives(self) -> None:
        services: list[FakeService] = []
        managers = ManagersByEngine({"parakeet": True, "whisper": False})
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.toml"
            controller = AppController(
                config_path=path,
                service_factory=lambda config: services.append(FakeService(config)) or services[-1],
                model_manager_factory=managers,
            )
            self.assertTrue(controller.start())

            self.assertTrue(controller.download_and_apply(AppConfig(engine="whisper")))

            self.assertEqual(load_config(path).engine, "whisper")
            self.assertEqual(controller.config.engine, "whisper")
            self.assertEqual(services[-1].config.engine, "whisper")
            self.assertEqual(services[0].stops, 1)

    def test_stop_cancels_download_without_waiting_for_it(self) -> None:
        manager = BlockingDownloadManager(lambda _state: None)
        services: list[FakeService] = []
        with tempfile.TemporaryDirectory() as temp_dir:
            controller = AppController(
                config_path=Path(temp_dir) / "config.toml",
                service_factory=lambda config: services.append(FakeService(config)) or services[-1],
                model_manager_factory=lambda *_args: manager,
            )
            result: list[bool] = []
            worker = threading.Thread(
                target=lambda: result.append(controller.download_and_start())
            )
            worker.start()
            self.assertTrue(manager.downloading.wait(2))

            stopper = threading.Thread(target=controller.stop)
            stopper.start()
            stopper.join(2)
            worker.join(2)

        self.assertFalse(stopper.is_alive())
        self.assertTrue(manager.cancelled.is_set())
        self.assertEqual(result, [False])
        self.assertEqual(services, [])
        self.assertEqual(controller.status, "stopped")

    def test_unreadable_config_falls_back_to_defaults_with_warning(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.toml"
            path.write_text('sounds = "loud"', encoding="utf-8")
            with self.assertLogs(level="ERROR"):
                controller = AppController(
                    config_path=path,
                    model_manager_factory=lambda *_args: FakeModelManager(
                        False, lambda _state: None
                    ),
                )

            self.assertEqual(controller.config, AppConfig())
            self.assertIn("sounds must be bool", controller.config_warning or "")
            self.assertEqual(len(list(Path(temp_dir).glob("config.toml.bad-*"))), 1)

    def test_missing_model_is_exposed_without_starting_service(self) -> None:
        services: list[FakeService] = []

        with tempfile.TemporaryDirectory() as temp_dir:
            controller = AppController(
                config_path=Path(temp_dir) / "config.toml",
                service_factory=lambda config: services.append(FakeService(config)) or services[-1],
                model_manager_factory=lambda _engine, _model, _language, callback: FakeModelManager(
                    False, callback
                ),
            )

            self.assertFalse(controller.start())

        self.assertEqual(controller.status, "model_missing")
        self.assertEqual(services, [])

    def test_config_from_newer_version_still_launches(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.toml"
            path.write_text('mode = "toggle"\nfuture_setting = true\n', encoding="utf-8")
            with self.assertLogs(level="WARNING"):
                controller = AppController(
                    config_path=path,
                    model_manager_factory=lambda _engine, _model, _language, callback: (
                        FakeModelManager(False, callback)
                    ),
                )

        self.assertEqual(controller.config.mode, "toggle")

    def test_apply_config_persists_and_restarts_service(self) -> None:
        services: list[FakeService] = []
        manager = FakeModelManager(True, lambda _state: None)

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.toml"
            controller = AppController(
                config_path=path,
                service_factory=lambda config: services.append(FakeService(config)) or services[-1],
                model_manager_factory=lambda _engine, _model, _language, callback: manager,
            )
            self.assertTrue(controller.start())

            self.assertTrue(controller.apply_config(AppConfig(mode="toggle")))

            self.assertEqual(load_config(path).mode, "toggle")
            self.assertEqual(len(services), 2)
            self.assertEqual(services[0].stops, 1)
            self.assertEqual(controller.status, "idle")

    def test_download_rechecks_cache_then_starts_service(self) -> None:
        services: list[FakeService] = []
        manager = FakeModelManager(False, lambda _state: None)

        with tempfile.TemporaryDirectory() as temp_dir:
            controller = AppController(
                config_path=Path(temp_dir) / "config.toml",
                service_factory=lambda config: services.append(FakeService(config)) or services[-1],
                model_manager_factory=lambda _engine, _model, _language, callback: manager,
            )

            self.assertTrue(controller.download_and_start())

        self.assertEqual(manager.downloads, 1)
        self.assertEqual(manager.checks, 1)
        self.assertEqual(len(services), 1)
        self.assertEqual(controller.status, "idle")

    def test_download_failure_does_not_start_service(self) -> None:
        services: list[FakeService] = []

        class FailingModelManager(FakeModelManager):
            def download(self) -> None:
                raise RuntimeError("child failed")

        manager = FailingModelManager(False, lambda _state: None)
        with tempfile.TemporaryDirectory() as temp_dir:
            controller = AppController(
                config_path=Path(temp_dir) / "config.toml",
                service_factory=lambda config: services.append(FakeService(config)) or services[-1],
                model_manager_factory=lambda _engine, _model, _language, callback: manager,
            )

            self.assertFalse(controller.download_and_start())

        self.assertEqual(controller.status, "error")
        self.assertIn("child failed", controller.last_error or "")
        self.assertEqual(services, [])

    def test_failed_service_start_is_stopped_to_release_model_memory(self) -> None:
        services: list[FakeService] = []
        manager = FakeModelManager(True, lambda _state: None)

        with tempfile.TemporaryDirectory() as temp_dir:
            controller = AppController(
                config_path=Path(temp_dir) / "config.toml",
                service_factory=lambda config: services.append(
                    FakeService(config, starts=False)
                )
                or services[-1],
                model_manager_factory=lambda _engine, _model, _language, callback: manager,
            )

            self.assertFalse(controller.start())

        self.assertEqual(services[0].stops, 1)
        self.assertEqual(controller.status, "error")

    def test_performance_data_is_forwarded_to_service(self) -> None:
        services: list[FakeService] = []
        manager = FakeModelManager(True, lambda _state: None)

        with tempfile.TemporaryDirectory() as temp_dir:
            controller = AppController(
                config_path=Path(temp_dir) / "config.toml",
                service_factory=lambda config: services.append(FakeService(config)) or services[-1],
                model_manager_factory=lambda _engine, _model, _language, callback: manager,
            )
            self.assertTrue(controller.start())

            self.assertEqual(controller.performance_text(), "performance")
            controller.clear_performance_data()
            self.assertEqual(services[0].performance_clears, 1)

    def test_cache_check_failure_becomes_recoverable_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            controller = AppController(
                config_path=Path(temp_dir) / "config.toml",
                model_manager_factory=lambda *_args: (_ for _ in ()).throw(
                    RuntimeError("cache index corrupt")
                ),
            )

            with self.assertLogs(level="ERROR"):
                self.assertFalse(controller.start())

        self.assertEqual(controller.status, "error")
        self.assertIn("cache index corrupt", controller.last_error or "")

    def test_service_factory_failure_becomes_recoverable_error(self) -> None:
        manager = FakeModelManager(True, lambda _state: None)
        with tempfile.TemporaryDirectory() as temp_dir:
            controller = AppController(
                config_path=Path(temp_dir) / "config.toml",
                service_factory=lambda _config: (_ for _ in ()).throw(
                    RuntimeError("engine construction failed")
                ),
                model_manager_factory=lambda *_args: manager,
            )

            with self.assertLogs(level="ERROR"):
                self.assertFalse(controller.start())

        self.assertEqual(controller.status, "error")
        self.assertIn("engine construction failed", controller.last_error or "")


if __name__ == "__main__":
    unittest.main()
