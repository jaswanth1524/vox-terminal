from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from dictate import autostart


class AutostartTests(unittest.TestCase):
    def test_migrates_legacy_launch_agent_to_app_login_item(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy = Path(temp_dir) / f"{autostart.LABEL}.plist"
            legacy.write_text("<plist/>", encoding="utf-8")
            service = object()
            with (
                mock.patch.object(autostart, "DESTINATION_PATH", legacy),
                mock.patch.object(autostart, "_is_app_bundle", return_value=True),
                mock.patch.object(autostart, "_launchctl") as launchctl,
                mock.patch.object(autostart, "_main_app_service", return_value=service),
                mock.patch.object(autostart, "_call_service") as call_service,
            ):
                migrated = autostart.migrate_legacy()

            self.assertTrue(migrated)
            self.assertFalse(legacy.exists())
            launchctl.assert_called_once_with("bootout", check=False)
            call_service.assert_called_once_with(service, "registerAndReturnError_")

    def test_migration_is_skipped_outside_app_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            legacy = Path(temp_dir) / f"{autostart.LABEL}.plist"
            legacy.write_text("<plist/>", encoding="utf-8")
            with (
                mock.patch.object(autostart, "DESTINATION_PATH", legacy),
                mock.patch.object(autostart, "_is_app_bundle", return_value=False),
            ):
                self.assertFalse(autostart.migrate_legacy())
            self.assertTrue(legacy.exists())

    def test_call_service_raises_on_rejected_request(self) -> None:
        service = mock.Mock()
        service.registerAndReturnError_.return_value = (False, "denied")

        with self.assertRaisesRegex(RuntimeError, "denied"):
            autostart._call_service(service, "registerAndReturnError_")

    def test_enable_outside_app_bundle_explains_install(self) -> None:
        with (
            mock.patch.object(autostart, "_is_app_bundle", return_value=False),
            self.assertRaisesRegex(RuntimeError, "make install"),
        ):
            autostart.enable()

    def test_reports_login_item_waiting_for_approval(self) -> None:
        service = mock.Mock()
        service.status.return_value = 2
        with (
            mock.patch.object(autostart, "_is_app_bundle", return_value=True),
            mock.patch.object(autostart, "_main_app_service", return_value=service),
        ):
            self.assertTrue(autostart.requires_approval())
            self.assertFalse(autostart.is_enabled())


if __name__ == "__main__":
    unittest.main()
