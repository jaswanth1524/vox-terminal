from __future__ import annotations

import unittest
from unittest import mock

from dictate import permissions
from dictate.permissions import (
    PRIVACY_PANES,
    Permission,
    PermissionReport,
    PermissionState,
    check_all,
)


class PermissionReportTests(unittest.TestCase):
    def test_missing_excludes_granted_and_unknown(self) -> None:
        report = check_all(
            {
                Permission.MICROPHONE: lambda: PermissionState.GRANTED,
                Permission.ACCESSIBILITY: lambda: PermissionState.DENIED,
                Permission.INPUT_MONITORING: lambda: PermissionState.UNKNOWN,
            }
        )

        self.assertEqual(report.missing, (Permission.ACCESSIBILITY,))
        self.assertFalse(report.all_granted)
        text = report.render("/Applications/Vox Terminal.app")
        self.assertIn("✓ Microphone: granted", text)
        self.assertIn("⚠︎ Accessibility: denied", text)
        self.assertIn("Grant the missing permissions to: /Applications/Vox Terminal.app", text)

    def test_all_granted_has_no_target_line(self) -> None:
        report = PermissionReport(
            {permission: PermissionState.GRANTED for permission in Permission}
        )

        self.assertTrue(report.all_granted)
        self.assertNotIn("Grant the missing", report.render("target"))

    def test_every_permission_has_a_specific_privacy_pane(self) -> None:
        for permission in Permission:
            self.assertIn("Privacy_", PRIVACY_PANES[permission])


class PermissionStateTests(unittest.TestCase):
    def test_microphone_status_codes_map_to_states(self) -> None:
        device = mock.Mock()
        with mock.patch.object(permissions, "_capture_device_class", return_value=device):
            for code, state in ((0, "not determined"), (2, "denied"), (3, "granted")):
                device.authorizationStatusForMediaType_.return_value = code
                self.assertEqual(permissions.microphone_state(), state)

    def test_input_monitoring_status_codes_map_to_states(self) -> None:
        for code, state in ((0, "granted"), (1, "denied"), (2, "not determined")):
            with mock.patch.object(
                permissions, "_iokit_function", return_value=lambda _kind, code=code: code
            ):
                self.assertEqual(permissions.input_monitoring_state(), state)

    def test_failed_checks_report_unknown(self) -> None:
        with mock.patch.object(permissions, "_capture_device_class", side_effect=OSError):
            self.assertEqual(permissions.microphone_state(), PermissionState.UNKNOWN)
        with mock.patch.object(permissions, "_iokit_function", side_effect=OSError):
            self.assertEqual(permissions.input_monitoring_state(), PermissionState.UNKNOWN)


class PermissionRequestTests(unittest.TestCase):
    def test_undetermined_microphone_shows_system_prompt_only(self) -> None:
        device = mock.Mock()
        with (
            mock.patch.object(
                permissions, "microphone_state", return_value=PermissionState.NOT_DETERMINED
            ),
            mock.patch.object(permissions, "_capture_device_class", return_value=device),
            mock.patch.object(permissions, "open_privacy_pane") as open_pane,
        ):
            permissions.request(Permission.MICROPHONE)

        device.requestAccessForMediaType_completionHandler_.assert_called_once()
        open_pane.assert_not_called()

    def test_denied_microphone_opens_settings_pane(self) -> None:
        with (
            mock.patch.object(permissions, "microphone_state", return_value=PermissionState.DENIED),
            mock.patch.object(permissions, "open_privacy_pane") as open_pane,
        ):
            permissions.request(Permission.MICROPHONE)

        open_pane.assert_called_once_with(Permission.MICROPHONE)

    def test_accessibility_uses_system_prompt(self) -> None:
        with (
            mock.patch.object(
                permissions, "accessibility_state", return_value=PermissionState.DENIED
            ) as state,
            mock.patch.object(permissions, "open_privacy_pane") as open_pane,
        ):
            permissions.request(Permission.ACCESSIBILITY)

        state.assert_called_once_with(prompt=True)
        open_pane.assert_not_called()

    def test_denied_input_monitoring_opens_pane(self) -> None:
        with (
            mock.patch.object(
                permissions, "input_monitoring_state", return_value=PermissionState.DENIED
            ),
            mock.patch.object(permissions, "open_privacy_pane") as open_pane,
        ):
            permissions.request(Permission.INPUT_MONITORING)

        open_pane.assert_called_once_with(Permission.INPUT_MONITORING)


if __name__ == "__main__":
    unittest.main()


class NewlyGrantedTests(unittest.TestCase):
    def test_only_missing_permissions_that_became_granted_count(self) -> None:
        from dictate.permissions import Permission, PermissionReport, PermissionState, newly_granted

        before = PermissionReport(
            {
                Permission.MICROPHONE: PermissionState.NOT_DETERMINED,
                Permission.ACCESSIBILITY: PermissionState.DENIED,
                Permission.INPUT_MONITORING: PermissionState.GRANTED,
            }
        )
        after = PermissionReport(
            {
                Permission.MICROPHONE: PermissionState.GRANTED,
                Permission.ACCESSIBILITY: PermissionState.UNKNOWN,
                Permission.INPUT_MONITORING: PermissionState.GRANTED,
            }
        )

        self.assertEqual(newly_granted(before, after), (Permission.MICROPHONE,))
