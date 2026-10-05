from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from dictate.model_manager import (
    MODEL_DOWNLOAD_BYTES,
    MODEL_REVISIONS,
    DownloadCancelledError,
    ModelManager,
    ModelProvisioningError,
    ModelState,
    downloaded_bytes,
    provision_model,
    provisioning_command,
    resolve_cached_model,
)
from dictate.network import PROVISIONING_ENV


class FakeProcess:
    """Popen stand-in; ``returncode=None`` blocks in wait() until terminated."""

    def __init__(self, *, returncode: int | None, ignores_terminate: bool = False) -> None:
        self.returncode = returncode
        self.ignores_terminate = ignores_terminate
        self.terminated = False
        self.killed = False
        self.waiting = threading.Event()
        self._exited = threading.Event()
        if returncode is not None:
            self._exited.set()

    def wait(self, timeout: float | None = None) -> int:
        self.waiting.set()
        if not self._exited.wait(timeout if timeout is not None else 5):
            raise subprocess.TimeoutExpired(["provision"], timeout or 0)
        assert self.returncode is not None
        return self.returncode

    def poll(self) -> int | None:
        return self.returncode if self._exited.is_set() else None

    def terminate(self) -> None:
        self.terminated = True
        if not self.ignores_terminate:
            self.returncode = -15
            self._exited.set()

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self._exited.set()


PARAKEET = "mlx-community/parakeet-tdt-0.6b-v2"


class ModelManagerTests(unittest.TestCase):
    @mock.patch("huggingface_hub.snapshot_download")
    def test_cached_lookup_prefers_pin_then_accepts_other_commit(
        self,
        snapshot_download: mock.Mock,
    ) -> None:
        def lookup(*, repo_id: str, revision: str | None, local_files_only: bool) -> str:
            if revision is not None:
                raise OSError("pinned commit not cached")
            return "/cache/older-snapshot"

        snapshot_download.side_effect = lookup

        self.assertEqual(resolve_cached_model(PARAKEET), Path("/cache/older-snapshot"))
        revisions = [call.kwargs["revision"] for call in snapshot_download.call_args_list]
        self.assertEqual(revisions, [MODEL_REVISIONS[PARAKEET], None])

    def test_refuses_download_without_enough_disk_space(self) -> None:
        popen = mock.Mock()
        states: list[ModelState] = []
        manager = ModelManager(
            "parakeet",
            PARAKEET,
            "en",
            states.append,
            popen=popen,
            disk_usage=lambda _path: SimpleNamespace(free=500_000_000),
        )

        with (
            mock.patch("dictate.model_manager.downloaded_bytes", return_value=0),
            self.assertRaisesRegex(ModelProvisioningError, "Not enough free disk space"),
        ):
            manager.download()

        popen.assert_not_called()
        self.assertEqual(states, [ModelState.ERROR])

    def test_progress_reports_fraction_of_known_size(self) -> None:
        manager = ModelManager("parakeet", PARAKEET, "en")
        half = MODEL_DOWNLOAD_BYTES[PARAKEET] // 2

        with mock.patch("dictate.model_manager.downloaded_bytes", return_value=half):
            self.assertAlmostEqual(manager.progress() or 0, 0.5, places=2)
        self.assertIsNone(ModelManager("whisper", "custom/model", "en").progress())

    def test_downloaded_bytes_counts_partial_blobs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            blobs = Path(temp_dir) / "models--org--name" / "blobs"
            blobs.mkdir(parents=True)
            (blobs / "a").write_bytes(b"x" * 10)
            (blobs / "b.incomplete").write_bytes(b"x" * 5)
            with mock.patch(
                "dictate.model_manager.model_cache_dir",
                return_value=blobs.parent,
            ):
                self.assertEqual(downloaded_bytes("org/name"), 15)

    @mock.patch("dictate.model_manager.resolve_cached_model")
    def test_failure_message_includes_last_child_log_line(self, _resolve: mock.Mock) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "model-download.log"

            def popen(_command: object, **kwargs: object) -> FakeProcess:
                stream = kwargs["stderr"]
                stream.write(b"Fetching 5 files: 40%\rFetching 5 files: 60%\r")  # type: ignore[attr-defined]
                stream.write(b"\nhuggingface_hub.errors.HfHubHTTPError: 503 Server Error\n")  # type: ignore[attr-defined]
                return FakeProcess(returncode=1)

            manager = ModelManager("whisper", "example/model", "en", popen=popen, log_path=log_path)
            with self.assertRaisesRegex(ModelProvisioningError, "503 Server Error"):
                manager.download()

    @mock.patch("huggingface_hub.snapshot_download", return_value="/cache/snapshot")
    def test_cached_check_never_allows_network(self, snapshot_download: mock.Mock) -> None:
        states: list[ModelState] = []

        self.assertTrue(
            ModelManager("whisper", "example/model", "en", states.append).is_available()
        )

        snapshot_download.assert_called_once_with(
            repo_id="example/model",
            revision=None,
            local_files_only=True,
        )
        self.assertEqual(states, [ModelState.CHECKING, ModelState.READY])

    @mock.patch("huggingface_hub.snapshot_download", side_effect=OSError("not cached"))
    def test_cached_model_resolver_returns_none_when_missing(
        self,
        snapshot_download: mock.Mock,
    ) -> None:
        self.assertIsNone(resolve_cached_model("example/missing"))
        snapshot_download.assert_called_once_with(
            repo_id="example/missing",
            revision=None,
            local_files_only=True,
        )

    @mock.patch("dictate.model_manager.resolve_cached_model")
    def test_download_uses_marked_child_and_rechecks_local_cache(
        self,
        resolve: mock.Mock,
    ) -> None:
        resolve.return_value = Path("/cache/snapshot")
        states: list[ModelState] = []
        popen = mock.Mock(return_value=FakeProcess(returncode=0))

        snapshot = ModelManager(
            "parakeet",
            "example/parakeet",
            "en",
            states.append,
            popen=popen,
        ).download()

        self.assertEqual(snapshot, Path("/cache/snapshot"))
        command = popen.call_args.args[0]
        self.assertEqual(command[:3], [sys.executable, "-m", "dictate"])
        self.assertIn("--provision-model", command)
        self.assertIn("example/parakeet", command)
        environment = popen.call_args.kwargs["env"]
        self.assertEqual(environment[PROVISIONING_ENV], "1")
        self.assertNotIn("HF_HUB_OFFLINE", environment)
        resolve.assert_called_once_with("example/parakeet")
        self.assertEqual(states, [ModelState.DOWNLOADING, ModelState.READY])

    @mock.patch("dictate.model_manager.resolve_cached_model", return_value=None)
    def test_download_fails_when_child_did_not_create_cache(
        self,
        _resolve: mock.Mock,
    ) -> None:
        states: list[ModelState] = []
        popen = mock.Mock(return_value=FakeProcess(returncode=0))

        with self.assertRaisesRegex(ModelProvisioningError, "not available"):
            ModelManager(
                "whisper", "example/model", "en", states.append, popen=popen
            ).download()

        popen.assert_called_once()
        self.assertEqual(states, [ModelState.DOWNLOADING, ModelState.ERROR])

    @mock.patch("dictate.model_manager.resolve_cached_model")
    def test_download_surfaces_child_failure(self, resolve: mock.Mock) -> None:
        states: list[ModelState] = []
        popen = mock.Mock(return_value=FakeProcess(returncode=1))

        with self.assertRaisesRegex(ModelProvisioningError, "exit status 1"):
            ModelManager(
                "whisper", "example/model", "en", states.append, popen=popen
            ).download()

        resolve.assert_not_called()
        self.assertEqual(states, [ModelState.DOWNLOADING, ModelState.ERROR])

    @mock.patch("dictate.model_manager.resolve_cached_model")
    def test_spawn_failure_is_a_provisioning_error(self, resolve: mock.Mock) -> None:
        popen = mock.Mock(side_effect=OSError("no executable"))

        with self.assertRaisesRegex(ModelProvisioningError, "no executable"):
            ModelManager("whisper", "example/model", "en", popen=popen).download()

        resolve.assert_not_called()

    @mock.patch("dictate.model_manager.resolve_cached_model")
    def test_cancel_terminates_child_and_reports_cancellation(
        self,
        resolve: mock.Mock,
    ) -> None:
        process = FakeProcess(returncode=None)
        states: list[ModelState] = []
        manager = ModelManager(
            "parakeet",
            "example/parakeet",
            "en",
            states.append,
            popen=mock.Mock(return_value=process),
        )
        result: list[BaseException] = []

        def download() -> None:
            try:
                manager.download()
            except BaseException as exc:
                result.append(exc)

        worker = threading.Thread(target=download)
        worker.start()
        self.assertTrue(process.waiting.wait(2))
        manager.cancel()
        worker.join(2)

        self.assertTrue(process.terminated)
        self.assertIsInstance(result[0], DownloadCancelledError)
        self.assertEqual(states, [ModelState.DOWNLOADING, ModelState.MISSING])
        resolve.assert_not_called()

    def test_cancel_before_spawn_never_starts_child(self) -> None:
        popen = mock.Mock()
        manager = ModelManager("whisper", "example/model", "en", popen=popen)
        manager.cancel()

        with self.assertRaises(DownloadCancelledError):
            manager.download()

        popen.assert_not_called()

    def test_cancel_kills_child_that_ignores_terminate(self) -> None:
        process = FakeProcess(returncode=None, ignores_terminate=True)
        manager = ModelManager("whisper", "example/model", "en")
        manager._process = process  # type: ignore[assignment]

        manager.cancel(timeout=0.01)

        self.assertTrue(process.killed)

    def test_frozen_app_relaunches_its_own_executable(self) -> None:
        with mock.patch.object(sys, "frozen", True, create=True):
            command = provisioning_command("whisper", "example/model", "en")

        self.assertEqual(command[0], sys.executable)
        self.assertEqual(command[1], "--provision-model")
        self.assertNotIn("-m", command)

    @mock.patch("dictate.model_manager.is_provisioning_process", return_value=False)
    def test_direct_in_process_provisioning_is_refused(self, _authorized: mock.Mock) -> None:
        with self.assertRaisesRegex(ModelProvisioningError, "Refusing"):
            provision_model("whisper", "example/model", "en")

    @mock.patch("dictate.model_manager.is_provisioning_process", return_value=True)
    @mock.patch("huggingface_hub.snapshot_download", return_value="/cache/downloaded")
    def test_authorized_child_downloads_without_warming_engine(
        self,
        snapshot_download: mock.Mock,
        _authorized: mock.Mock,
    ) -> None:
        path = provision_model("parakeet", "example/parakeet", "en")

        self.assertEqual(path, Path("/cache/downloaded"))
        snapshot_download.assert_called_once_with(
            repo_id="example/parakeet",
            revision=None,
            local_files_only=False,
        )

    @mock.patch("dictate.model_manager.is_provisioning_process", return_value=True)
    @mock.patch("huggingface_hub.snapshot_download", return_value="/cache/downloaded")
    def test_known_model_downloads_pinned_revision(
        self,
        snapshot_download: mock.Mock,
        _authorized: mock.Mock,
    ) -> None:
        provision_model("parakeet", PARAKEET, "en")

        self.assertEqual(
            snapshot_download.call_args.kwargs["revision"], MODEL_REVISIONS[PARAKEET]
        )

    def tearDown(self) -> None:
        os.environ.pop(PROVISIONING_ENV, None)


if __name__ == "__main__":
    unittest.main()
