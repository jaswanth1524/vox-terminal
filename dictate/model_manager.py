from __future__ import annotations

import subprocess
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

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

        snapshot = snapshot_download(repo_id=model_id, local_files_only=True)
    except Exception:
        return None
    return Path(snapshot)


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

    snapshot = snapshot_download(repo_id=model, local_files_only=False)
    return Path(snapshot)


@dataclass
class ModelManager:
    engine: str
    model: str
    language: str
    state_callback: StateCallback | None = None
    popen: Callable[..., subprocess.Popen[bytes]] = subprocess.Popen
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

    def download(self) -> Path:
        """Run the one explicitly online operation in a fresh child process."""

        install_offline_guard()
        self._set_state(ModelState.DOWNLOADING)
        command = provisioning_command(self.engine, self.model, self.language)
        try:
            with self._process_lock:
                if self._cancelled.is_set():
                    raise DownloadCancelledError("Model download was cancelled.")
                self._process = self.popen(command, env=provisioning_environment())
            returncode = self._process.wait()
        except OSError as exc:
            self._set_state(ModelState.ERROR)
            raise ModelProvisioningError(f"Model download process failed: {exc}") from exc
        finally:
            with self._process_lock:
                self._process = None
        if self._cancelled.is_set():
            self._set_state(ModelState.MISSING)
            raise DownloadCancelledError("Model download was cancelled.")
        if returncode != 0:
            self._set_state(ModelState.ERROR)
            raise ModelProvisioningError(
                f"Model download process failed with exit status {returncode}."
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
