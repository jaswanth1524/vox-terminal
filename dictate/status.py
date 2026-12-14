from __future__ import annotations

from enum import StrEnum


class ServiceStatus(StrEnum):
    """Lifecycle states shown in the menu bar.

    Members are strings, so callbacks and comparisons that use the plain values
    keep working. Model onboarding states live in ``model_manager.ModelState``.
    """

    STOPPED = "stopped"
    LOADING = "loading"
    IDLE = "idle"
    RECORDING = "recording"
    TRANSCRIBING = "transcribing"
    ERROR = "error"
