from __future__ import annotations

import logging
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from dictate import logging_config
from dictate.logging_config import configure_logging


class LoggingConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        # configure_logging installs process-wide hooks and handlers; restore them
        # so later tests never log into this test's deleted temporary directory.
        root = logging.getLogger()
        saved_handlers = root.handlers[:]
        saved_level = root.level
        saved_hooks = (sys.excepthook, threading.excepthook)

        def restore() -> None:
            for handler in root.handlers[:]:
                if handler not in saved_handlers:
                    root.removeHandler(handler)
                    handler.close()
            for handler in saved_handlers:
                if handler not in root.handlers:
                    root.addHandler(handler)
            root.setLevel(saved_level)
            sys.excepthook, threading.excepthook = saved_hooks

        self.addCleanup(restore)

    def test_configure_logging_creates_rotating_log(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "logs" / "vox-terminal.log"

            configure_logging(log_file)
            logging.getLogger("test").warning("written to durable log")
            for handler in logging.getLogger().handlers:
                handler.flush()

            self.assertIn("written to durable log", log_file.read_text(encoding="utf-8"))
            self.assertTrue((log_file.parent / "crash.log").exists())

    def test_cleanup_restores_process_hooks(self) -> None:
        before = (sys.excepthook, threading.excepthook)
        with tempfile.TemporaryDirectory() as temp_dir:
            configure_logging(Path(temp_dir) / "vox-terminal.log")
            self.doCleanups()

        self.assertEqual((sys.excepthook, threading.excepthook), before)

    def test_log_file_permission_failure_uses_temporary_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            requested = Path(temp_dir) / "protected" / "vox-terminal.log"
            fallback_root = Path(temp_dir) / "temporary"
            real_factory = logging_config._file_handler

            def fail_requested_path(path: Path) -> logging.Handler:
                if path == requested:
                    raise PermissionError("sandbox denied log file")
                return real_factory(path)

            with (
                mock.patch("dictate.logging_config._file_handler", side_effect=fail_requested_path),
                mock.patch(
                    "dictate.logging_config.tempfile.gettempdir", return_value=fallback_root
                ),
            ):
                selected = configure_logging(requested)

            self.assertEqual(selected, fallback_root / "Vox Terminal" / requested.name)
            self.assertTrue(selected.exists())

    def test_stream_only_logging_creates_no_log_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            log_file = Path(temp_dir) / "logs" / "vox-terminal.log"

            configure_logging(log_file, foreground=True, to_file=False)
            logging.getLogger("test").warning("child output")

            self.assertFalse(log_file.exists())


if __name__ == "__main__":
    unittest.main()
