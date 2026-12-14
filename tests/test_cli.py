from __future__ import annotations

import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from dictate.__main__ import main


class CliTests(unittest.TestCase):
    @mock.patch("dictate.__version__", "0+unknown")
    def test_self_test_rejects_missing_package_metadata(self) -> None:
        with mock.patch.object(sys, "argv", ["vox-terminal", "--self-test"]):
            result = main()

        self.assertEqual(result, 1)

    @mock.patch("dictate.logging_config.configure_logging")
    @mock.patch("dictate.__main__.load_config")
    @mock.patch("dictate.model_manager.ModelManager")
    def test_download_model_relaunches_provisioning_child(
        self,
        manager_type: mock.Mock,
        load_config: mock.Mock,
        _configure_logging: mock.Mock,
    ) -> None:
        load_config.return_value = SimpleNamespace(
            engine="parakeet",
            selected_model="example/parakeet",
            language="en",
        )
        with mock.patch.object(sys, "argv", ["vox-terminal", "--download-model"]):
            result = main()

        self.assertEqual(result, 0)
        manager_type.assert_called_once_with("parakeet", "example/parakeet", "en")
        manager_type.return_value.download.assert_called_once_with()

    @mock.patch("dictate.logging_config.configure_logging")
    @mock.patch("dictate.__main__.is_provisioning_process", return_value=False)
    def test_hidden_provisioning_command_requires_child_marker(
        self,
        _is_provisioning: mock.Mock,
        _configure_logging: mock.Mock,
    ) -> None:
        arguments = [
            "vox-terminal",
            "--provision-model",
            "--engine",
            "whisper",
            "--model",
            "example/model",
            "--language",
            "en",
        ]
        with mock.patch.object(sys, "argv", arguments):
            result = main()

        self.assertEqual(result, 2)

    @mock.patch("dictate.logging_config.configure_logging")
    @mock.patch("dictate.__main__.is_provisioning_process", return_value=True)
    @mock.patch("dictate.model_manager.provision_model")
    def test_marked_provisioning_child_downloads_then_exits(
        self,
        provision: mock.Mock,
        _is_provisioning: mock.Mock,
        _configure_logging: mock.Mock,
    ) -> None:
        arguments = [
            "vox-terminal",
            "--provision-model",
            "--engine",
            "whisper",
            "--model",
            "example/model",
            "--language",
            "en",
        ]
        with mock.patch.object(sys, "argv", arguments):
            result = main()

        self.assertEqual(result, 0)
        provision.assert_called_once_with("whisper", "example/model", "en")

    @mock.patch("dictate.logging_config.configure_logging")
    @mock.patch("dictate.performance_audit.main", return_value=0)
    def test_installed_app_audit_measures_its_own_bundle(
        self,
        audit_main: mock.Mock,
        _configure_logging: mock.Mock,
    ) -> None:
        executable = "/Applications/Vox Terminal.app/Contents/MacOS/Vox Terminal"
        with (
            mock.patch.object(sys, "argv", ["vox-terminal", "--performance-audit"]),
            mock.patch.object(sys, "executable", executable),
            mock.patch.object(sys, "frozen", True, create=True),
        ):
            result = main()

        self.assertEqual(result, 0)
        arguments = audit_main.call_args.args[0]
        self.assertEqual(
            arguments[arguments.index("--app-path") + 1],
            "/Applications/Vox Terminal.app",
        )

    @mock.patch("dictate.logging_config.configure_logging")
    @mock.patch("dictate.performance_audit.main", return_value=0)
    def test_source_audit_keeps_repository_default(
        self,
        audit_main: mock.Mock,
        _configure_logging: mock.Mock,
    ) -> None:
        with mock.patch.object(sys, "argv", ["vox-terminal", "--performance-audit"]):
            main()

        self.assertNotIn("--app-path", audit_main.call_args.args[0])

    def test_entry_point_defers_audio_keyboard_and_ml_imports(self) -> None:
        probe = (
            "import sys, dictate.__main__; "
            "print(sorted(m for m in ('sounddevice', 'Quartz', 'pynput', 'mlx.core') "
            "if m in sys.modules))"
        )
        result = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=True,
        )

        self.assertEqual(result.stdout.strip(), "[]")

    def test_module_entry_point_runs_main(self) -> None:
        # `python -m dictate` is the documented debug command and the source-mode
        # model-download child; it must actually dispatch to main(). --help keeps
        # MLX out of the default suite while still proving argparse ran.
        result = subprocess.run(
            [sys.executable, "-m", "dictate", "--help"],
            capture_output=True,
            text=True,
            timeout=60,
        )

        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertIn("--no-menubar", result.stdout)


if __name__ == "__main__":
    unittest.main()
