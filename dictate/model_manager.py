from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from .network import (
    PROVISIONING_FLAG,
    install_offline_guard,
    is_provisioning_process,
    provisioning_environment,
)


class ModelState(StrEnum):
    CHECKING = "checking_model"
    MISSING = "model_missing"
    DOWNLOADING = "downloading_model"
    WARMING = "warming_model"
    READY = "model_ready"
    ERROR = "error"


# Commits the release gates were measured against. New downloads fetch exactly
# these; an existing cache of another commit is still accepted.
MODEL_REVISIONS = {
    "mlx-community/parakeet-tdt-0.6b-v2": "8ae155301e23d820d82aa60d24817c900e69e487",
    "mlx-community/whisper-large-v3-turbo": "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb",
}
# Approximate download sizes, used for the free-space check and progress.
MODEL_DOWNLOAD_BYTES = {
    "mlx-community/parakeet-tdt-0.6b-v2": 2_470_000_000,
    "mlx-community/whisper-large-v3-turbo": 1_610_000_000,
}
# Headroom for temporary .incomplete files while blobs are renamed into place.
DISK_SPACE_FACTOR = 1.2


def describe_size(byte_count: int) -> str:
    return f"about {byte_count / 1_000_000_000:.1f} GB"


class ModelProvisioningError(RuntimeError):
    pass


class DownloadCancelledError(ModelProvisioningError):
    pass


StateCallback = Callable[[ModelState], None]


def resolve_cached_model(model_id: str) -> Path | None:
    """Resolve a complete model snapshot without allowing a network fallback."""

    install_offline_guard()
    local_path = Path(model_id).expanduser()
    if local_path.exists():
        return local_path.resolve()
    try:
        from huggingface_hub import snapshot_download
    except Exception:  # noqa: BLE001 - huggingface_hub raises many types
        return None
    # Prefer the pinned commit, then any complete cached snapshot.
    for revision in dict.fromkeys((MODEL_REVISIONS.get(model_id), None)):
        try:
            snapshot = snapshot_download(
                repo_id=model_id,
                revision=revision,
                local_files_only=True,
            )
        except Exception:  # noqa: BLE001 - huggingface_hub raises many types
            logging.debug("No cached snapshot for %s@%s.", model_id, revision, exc_info=True)
            continue
        return Path(snapshot)
    return None


def model_cache_dir(model_id: str) -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}"


def downloaded_bytes(model_id: str) -> int:
    """Bytes already on disk for a model, including partially downloaded blobs."""

    blobs = model_cache_dir(model_id) / "blobs"
    try:
        return sum(entry.stat().st_size for entry in blobs.iterdir() if entry.is_file())
    except OSError:
        return 0


def provisioning_command(
    engine: str,
    model: str,
    language: str,
) -> list[str]:
    arguments = [
        PROVISIONING_FLAG,
        "--engine",
        engine,
        "--model",
        model,
        "--language",
        language,
    ]
    if getattr(sys, "frozen", False):
        return [sys.executable, *arguments]
    return [sys.executable, "-m", "dictate", *arguments]


def provision_model(engine: str, model: str, language: str) -> Path:
    """Download one model inside the explicitly authorized provisioning child."""

    if not is_provisioning_process():
        raise ModelProvisioningError("Refusing model download outside provisioning process")
    if engine not in {"whisper", "parakeet"}:
        raise ValueError(f"Unsupported transcription engine: {engine}")
    if not model.strip():
        raise ValueError("Model identifier must not be empty")
    if not language.strip():
        raise ValueError("Language must not be empty")

    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        repo_id=model,
        revision=MODEL_REVISIONS.get(model),
        local_files_only=False,
    )
    return Path(snapshot)


@dataclass
class ModelManager:
    engine: str
    model: str
    language: str
    state_callback: StateCallback | None = None
    popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen
    # Child output goes here so a failure can be explained; progress bars only.
    log_path: Path | None = None
    disk_usage: Callable[[Path], Any] = shutil.disk_usage
    _process: subprocess.Popen[bytes] | None = field(default=None, init=False)
    _cancelled: threading.Event = field(default_factory=threading.Event, init=False)
    _process_lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def _set_state(self, state: ModelState) -> None:
        if self.state_callback is not None:
            self.state_callback(state)

    def is_available(self) -> bool:
        """Return whether the complete model snapshot is already cached."""

        self._set_state(ModelState.CHECKING)
        if resolve_cached_model(self.model) is None:
            self._set_state(ModelState.MISSING)
            return False
        self._set_state(ModelState.READY)
        return True

    @property
    def expected_bytes(self) -> int | None:
        return MODEL_DOWNLOAD_BYTES.get(self.model)

    def progress(self) -> float | None:
        """Fraction downloaded so far, when the model's size is known."""

        expected = self.expected_bytes
        if not expected:
            return None
        return min(1.0, downloaded_bytes(self.model) / expected)

    def _check_disk_space(self) -> None:
        expected = self.expected_bytes
        if not expected:
            return
        cache = model_cache_dir(self.model)
        probe = next((path for path in (cache, *cache.parents) if path.exists()), Path("/"))
        needed = int(expected * DISK_SPACE_FACTOR) - downloaded_bytes(self.model)
        free = int(self.disk_usage(probe).free)
        if free < needed:
            raise ModelProvisioningError(
                f"Not enough free disk space for the {self.engine} model: "
                f"{describe_size(needed)} needed, {describe_size(free)} available."
            )

    def download(self) -> Path:
        """Run the one explicitly online operation in a fresh child process."""

        install_offline_guard()
        try:
            self._check_disk_space()
        except ModelProvisioningError:
            self._set_state(ModelState.ERROR)
            raise
        self._set_state(ModelState.DOWNLOADING)
        command = provisioning_command(self.engine, self.model, self.language)
        log_file = None
        try:
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                log_file = self.log_path.open("wb")
            with self._process_lock:
                if self._cancelled.is_set():
                    raise DownloadCancelledError("Model download was cancelled.")
                self._process = self.popen(
                    command,
                    env=provisioning_environment(),
                    stdout=log_file,
                    stderr=log_file,
                )
            returncode = self._process.wait()
        except OSError as exc:
            self._set_state(ModelState.ERROR)
            raise ModelProvisioningError(f"Model download process failed: {exc}") from exc
        finally:
            with self._process_lock:
                self._process = None
            if log_file is not None:
                log_file.close()
        if self._cancelled.is_set():
            self._set_state(ModelState.MISSING)
            raise DownloadCancelledError("Model download was cancelled.")
        if returncode != 0:
            self._set_state(ModelState.ERROR)
            detail = self._last_log_line()
            raise ModelProvisioningError(
                f"Model download process failed with exit status {returncode}."
                + (f" {detail}" if detail else "")
            )

        snapshot = resolve_cached_model(self.model)
        if snapshot is None:
            self._set_state(ModelState.ERROR)
            raise ModelProvisioningError(
                "Model download finished, but the snapshot is not available in the local cache."
            )
        self._set_state(ModelState.READY)
        return snapshot

    def cancel(self, timeout: float = 2.0) -> None:
        """Stop an in-flight download child; safe to call from any thread."""

        self._cancelled.set()
        with self._process_lock:
            process = self._process
        if process is None or process.poll() is not None:
            return
        process.terminate()
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=timeout)

    def _last_log_line(self) -> str | None:
        if self.log_path is None:
            return None
        try:
            text = self.log_path.read_bytes()[-4096:].decode("utf-8", errors="replace")
        except OSError:
            return None
        # Progress bars redraw with carriage returns; keep the final real message.
        lines = [line.strip() for line in text.replace("\r", "\n").splitlines()]
        return next((line for line in reversed(lines) if line), None)
