from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

# Label of the LaunchAgent written by pre-app source installs; only migrated away.
LABEL = "com.user.dictate"
DESTINATION_PATH = Path("~/Library/LaunchAgents").expanduser() / f"{LABEL}.plist"


# SMAppServiceStatus values.
_STATUS_ENABLED = 1
_STATUS_REQUIRES_APPROVAL = 2
LOGIN_ITEMS_SETTINGS = "x-apple.systempreferences:com.apple.LoginItems-Settings.extension"


def is_enabled() -> bool:
    if _is_app_bundle():
        return int(_main_app_service().status()) == _STATUS_ENABLED
    return DESTINATION_PATH.exists()


def requires_approval() -> bool:
    """Registered, but waiting for the user to allow it in Login Items settings."""

    if not _is_app_bundle():
        return False
    return int(_main_app_service().status()) == _STATUS_REQUIRES_APPROVAL


def open_login_items_settings() -> None:
    subprocess.run(["/usr/bin/open", LOGIN_ITEMS_SETTINGS], check=False)


def enable() -> None:
    if _is_app_bundle():
        _call_service(_main_app_service(), "registerAndReturnError_")
        return
    raise RuntimeError(
        "Start at Login is available after installing Vox Terminal.app. "
        "Run `make install`, then launch the app from ~/Applications."
    )


def disable() -> None:
    if _is_app_bundle():
        _call_service(_main_app_service(), "unregisterAndReturnError_")
        return
    _launchctl("bootout", check=False)
    DESTINATION_PATH.unlink(missing_ok=True)


def migrate_legacy() -> bool:
    """Remove the old repo-bound LaunchAgent and preserve login startup."""

    if not _is_app_bundle() or not DESTINATION_PATH.exists():
        return False
    _launchctl("bootout", check=False)
    DESTINATION_PATH.unlink(missing_ok=True)
    _call_service(_main_app_service(), "registerAndReturnError_")
    return True


def _is_app_bundle() -> bool:
    try:
        from Foundation import NSBundle

        return str(NSBundle.mainBundle().bundlePath()).endswith(".app")
    except Exception:  # noqa: BLE001 - PyObjC bundle lookup
        return False


def _main_app_service() -> Any:
    import objc

    objc.loadBundle(
        "ServiceManagement",
        globals(),
        bundle_path="/System/Library/Frameworks/ServiceManagement.framework",
    )
    service_class = objc.lookUpClass("SMAppService")
    return service_class.mainAppService()


def _call_service(service: Any, method_name: str) -> None:
    result = getattr(service, method_name)(None)
    if isinstance(result, tuple):
        succeeded, error = result
    else:
        succeeded, error = bool(result), None
    if not succeeded:
        raise RuntimeError(str(error or "macOS rejected the login item request"))


def _launchctl(action: str, *, check: bool) -> None:
    domain = f"gui/{os.getuid()}"
    command = ["/bin/launchctl", action, domain]
    if action == "bootstrap":
        command.append(str(DESTINATION_PATH))
    else:
        command.append(LABEL)
    subprocess.run(command, check=check, capture_output=True, text=True)
