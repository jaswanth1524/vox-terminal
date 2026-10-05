from __future__ import annotations

import shutil
import sys
from pathlib import Path


def running_app_bundle(
    *,
    executable: str | None = None,
    frozen: bool | None = None,
) -> Path | None:
    """Return the enclosing ``.app`` when running from the packaged bundle."""

    executable_path = Path(executable or sys.executable)
    is_frozen = getattr(sys, "frozen", False) if frozen is None else frozen
    if is_frozen and len(executable_path.parents) >= 3:
        app_path = executable_path.parents[2]
        if app_path.suffix == ".app":
            return app_path
    return None


def permission_target_description(
    *,
    executable: str | None = None,
    frozen: bool | None = None,
) -> str:
    app_path = running_app_bundle(executable=executable, frozen=frozen)
    if app_path is not None:
        return str(app_path)
    return "the launching terminal app and virtual-environment Python"


def check_input_device() -> tuple[bool, str]:
    try:
        import sounddevice as sd

        device = sd.query_devices(kind="input")
    except Exception as exc:  # noqa: BLE001 - diagnostics report every failure
        return False, f"No usable default input device: {exc}"
    name = device.get("name", "unknown") if isinstance(device, dict) else "unknown"
    return True, f"Default input device: {name}"


def main() -> int:
    from .permissions import check_all

    print(f"Python: {sys.executable}")
    print(f"afplay: {shutil.which('afplay') or 'missing'}")
    device_ok, device_message = check_input_device()
    print(f"{'OK' if device_ok else 'WARN'}: {device_message}")
    report = check_all()
    print()
    print(report.render(permission_target_description()))
    return 0 if device_ok and report.all_granted else 1


if __name__ == "__main__":
    raise SystemExit(main())
