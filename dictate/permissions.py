from __future__ import annotations

import ctypes
import ctypes.util
import logging
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class PermissionState(StrEnum):
    GRANTED = "granted"
    DENIED = "denied"
    NOT_DETERMINED = "not determined"
    UNKNOWN = "unknown"


class Permission(StrEnum):
    MICROPHONE = "Microphone"
    ACCESSIBILITY = "Accessibility"
    INPUT_MONITORING = "Input Monitoring"


# Event taps only pick these up in a freshly launched process.
RELAUNCH_PERMISSIONS = frozenset({Permission.ACCESSIBILITY, Permission.INPUT_MONITORING})


PRIVACY_PANES = {
    Permission.MICROPHONE: (
        "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
    ),
    Permission.ACCESSIBILITY: (
        "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
    ),
    Permission.INPUT_MONITORING: (
        "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
    ),
}

PERMISSION_PURPOSES = {
    Permission.MICROPHONE: "records your voice while the hotkey is active",
    Permission.ACCESSIBILITY: "pastes the transcript into the focused app",
    Permission.INPUT_MONITORING: "detects the dictation hotkey in every app",
}

# AVAuthorizationStatus values.
_AV_STATES = {
    0: PermissionState.NOT_DETERMINED,
    1: PermissionState.DENIED,  # restricted by policy
    2: PermissionState.DENIED,
    3: PermissionState.GRANTED,
}
# IOHIDAccessType values.
_HID_STATES = {
    0: PermissionState.GRANTED,
    1: PermissionState.DENIED,
    2: PermissionState.NOT_DETERMINED,
}
_AV_MEDIA_TYPE_AUDIO = "soun"
_IOHID_REQUEST_TYPE_LISTEN_EVENT = 1


def _capture_device_class() -> Any:
    import objc

    objc.loadBundle(
        "AVFoundation",
        {},
        bundle_path="/System/Library/Frameworks/AVFoundation.framework",
    )
    return objc.lookUpClass("AVCaptureDevice")


def _iokit_function(name: str) -> Any:
    path = ctypes.util.find_library("IOKit")
    if path is None:
        raise OSError("IOKit is unavailable")
    function = getattr(ctypes.cdll.LoadLibrary(path), name)
    function.restype = ctypes.c_uint32
    function.argtypes = [ctypes.c_uint32]
    return function


def microphone_state() -> PermissionState:
    try:
        status = int(_capture_device_class().authorizationStatusForMediaType_(_AV_MEDIA_TYPE_AUDIO))
    except Exception:  # noqa: BLE001 - PyObjC/IOKit boundary
        logging.debug("Microphone permission check failed.", exc_info=True)
        return PermissionState.UNKNOWN
    return _AV_STATES.get(status, PermissionState.UNKNOWN)


def accessibility_state(*, prompt: bool = False) -> PermissionState:
    try:
        from ApplicationServices import (
            AXIsProcessTrustedWithOptions,
            kAXTrustedCheckOptionPrompt,
        )

        trusted = AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: prompt})
    except Exception:  # noqa: BLE001 - PyObjC/IOKit boundary
        logging.debug("Accessibility permission check failed.", exc_info=True)
        return PermissionState.UNKNOWN
    return PermissionState.GRANTED if trusted else PermissionState.DENIED


def input_monitoring_state() -> PermissionState:
    try:
        status = int(_iokit_function("IOHIDCheckAccess")(_IOHID_REQUEST_TYPE_LISTEN_EVENT))
    except Exception:  # noqa: BLE001 - PyObjC/IOKit boundary
        logging.debug("Input Monitoring permission check failed.", exc_info=True)
        return PermissionState.UNKNOWN
    return _HID_STATES.get(status, PermissionState.UNKNOWN)


CHECKS: dict[Permission, Callable[[], PermissionState]] = {
    Permission.MICROPHONE: microphone_state,
    Permission.ACCESSIBILITY: accessibility_state,
    Permission.INPUT_MONITORING: input_monitoring_state,
}


@dataclass(frozen=True)
class PermissionReport:
    states: dict[Permission, PermissionState]

    @property
    def missing(self) -> tuple[Permission, ...]:
        """Permissions that are definitely not granted (unknown is not nagged)."""

        return tuple(
            permission
            for permission, state in self.states.items()
            if state in {PermissionState.DENIED, PermissionState.NOT_DETERMINED}
        )

    @property
    def all_granted(self) -> bool:
        return not self.missing

    def render(self, target: str) -> str:
        lines = []
        for permission, state in self.states.items():
            mark = "✓" if state == PermissionState.GRANTED else "⚠︎"
            lines.append(f"{mark} {permission}: {state} — {PERMISSION_PURPOSES[permission]}")
        if self.missing:
            lines.append("")
            lines.append(f"Grant the missing permissions to: {target}")
        return "\n".join(lines)


def newly_granted(before: PermissionReport, after: PermissionReport) -> tuple[Permission, ...]:
    """Permissions missing in ``before`` that ``after`` reports as granted."""

    return tuple(
        permission
        for permission in before.missing
        if after.states.get(permission) == PermissionState.GRANTED
    )


def check_all(checks: dict[Permission, Callable[[], PermissionState]] = CHECKS) -> PermissionReport:
    return PermissionReport({permission: check() for permission, check in checks.items()})


def request(permission: Permission) -> None:
    """Use the system prompt where macOS still offers one; otherwise open the pane."""

    try:
        if permission == Permission.MICROPHONE:
            if microphone_state() == PermissionState.NOT_DETERMINED:
                _capture_device_class().requestAccessForMediaType_completionHandler_(
                    _AV_MEDIA_TYPE_AUDIO, lambda _granted: None
                )
                return
        elif permission == Permission.ACCESSIBILITY:
            # The system dialog adds the app to the list and links to Settings.
            if accessibility_state(prompt=True) != PermissionState.UNKNOWN:
                return
        elif input_monitoring_state() == PermissionState.NOT_DETERMINED:
            _iokit_function("IOHIDRequestAccess")(_IOHID_REQUEST_TYPE_LISTEN_EVENT)
            return
    except Exception:  # noqa: BLE001 - PyObjC/IOKit boundary
        logging.debug("Permission request failed for %s.", permission, exc_info=True)
    open_privacy_pane(permission)


def open_privacy_pane(permission: Permission) -> None:
    subprocess.run(["/usr/bin/open", PRIVACY_PANES[permission]], check=False)
