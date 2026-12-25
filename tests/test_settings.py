from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

from dictate.config import AppConfig, PhraseRule
from dictate.settings import (
    ENGINE_TITLES,
    HOTKEY_TITLES,
    SettingsDialog,
    SettingsForm,
    _SettingsActions,
    config_from_form,
    engine_uses_language,
    ensure_edit_menu,
    format_phrase_rules,
    input_device_from_title,
    input_device_title,
    input_device_titles,
    language_code,
    language_title,
    language_titles,
    parse_phrase_rules,
    save_button_title,
)


class PhraseRuleSettingsTests(unittest.TestCase):
    def test_parses_unicode_and_splits_only_the_first_delimiter(self) -> None:
        rules = parse_phrase_rules(
            "  café au lait => Café ☕  \narrow => left => right",
            "Replacements",
        )

        self.assertEqual(
            rules,
            (
                PhraseRule(spoken="café au lait", output="Café ☕"),
                PhraseRule(spoken="arrow", output="left => right"),
            ),
        )

    def test_decodes_only_supported_output_escapes(self) -> None:
        rules = parse_phrase_rules(
            "new line => \\n\nspace => \\s\nindent => \\t\nbackslash => \\\\",
            "Voice macros",
        )

        self.assertEqual(
            rules,
            (
                PhraseRule(spoken="new line", output="\n"),
                PhraseRule(spoken="space", output=" "),
                PhraseRule(spoken="indent", output="\t"),
                PhraseRule(spoken="backslash", output="\\"),
            ),
        )

    def test_does_not_decode_escapes_in_spoken_phrase(self) -> None:
        rules = parse_phrase_rules(r"C:\temp => destination", "Replacements")

        self.assertEqual(rules, (PhraseRule(spoken=r"C:\temp", output="destination"),))

    def test_ignores_blank_lines(self) -> None:
        self.assertEqual(parse_phrase_rules(" \n\t\n", "Voice macros"), ())

    def test_format_round_trips_control_characters_and_unicode(self) -> None:
        rules = (
            PhraseRule(spoken="new line", output="\n"),
            PhraseRule(spoken="indent", output="\t"),
            PhraseRule(spoken="Windows path", output=r"C:\temp\file"),
            PhraseRule(spoken="coffee", output="café ☕"),
        )

        formatted = format_phrase_rules(rules)

        self.assertIn(r"new line => \n", formatted)
        self.assertIn(r"indent => \t", formatted)
        self.assertIn(r"Windows path => C:\\temp\\file", formatted)
        self.assertEqual(parse_phrase_rules(formatted, "Replacements"), rules)

    def test_format_round_trips_intentional_edge_spaces(self) -> None:
        rules = (PhraseRule(spoken="signature", output="  Best,  "),)

        self.assertEqual(
            parse_phrase_rules(format_phrase_rules(rules), "Voice macros"),
            rules,
        )

    def test_preserves_non_ascii_edge_whitespace(self) -> None:
        em_space = "\u2003"
        no_break_space = "\u00a0"
        rule = PhraseRule(
            spoken=f"{em_space}spoken{no_break_space}",
            output=f"{no_break_space}output{em_space}",
        )

        parsed = parse_phrase_rules(
            f" \t{rule.spoken}\t => \t{rule.output} \t",
            "Replacements",
        )

        expected = PhraseRule(spoken="spoken", output=rule.output)
        self.assertEqual(parsed, (expected,))
        self.assertEqual(
            parse_phrase_rules(format_phrase_rules(parsed), "Replacements"),
            (expected,),
        )

    def test_reports_field_and_line_for_invalid_rules(self) -> None:
        invalid_rules = {
            "missing delimiter": "not a rule",
            "spoken phrase is empty": " => output",
            "output is empty": "spoken =>  ",
            "unsupported escape": r"spoken => \q",
            "dangling escape": "spoken => \\",
        }
        for expected_error, invalid_rule in invalid_rules.items():
            with (
                self.subTest(expected_error=expected_error),
                self.assertRaisesRegex(
                    ValueError,
                    rf"Voice macros, line 2: .*{expected_error}",
                ),
            ):
                parse_phrase_rules(f"\n{invalid_rule}", "Voice macros")


class LineBreakEscapeTests(unittest.TestCase):
    def test_carriage_returns_and_unicode_line_breaks_round_trip(self) -> None:
        rules = (
            PhraseRule("a", "x\ry"),
            PhraseRule("b", "p\u2028q\x85r\x0bs"),
        )

        text = format_phrase_rules(rules)

        self.assertEqual(len(text.splitlines()), 2)
        self.assertEqual(parse_phrase_rules(text, "Replacements"), rules)

    def test_unicode_escape_requires_four_hex_digits(self) -> None:
        with self.assertRaisesRegex(ValueError, "four hex digits"):
            parse_phrase_rules("a => \\u12", "Replacements")


class SettingsActionsTests(unittest.TestCase):
    def test_invalid_rules_show_error_without_closing_dialog(self) -> None:
        dialog = SimpleNamespace(
            accepted=False,
            updated_config=None,
            _read_config=Mock(side_effect=ValueError("Voice macros, line 2: invalid")),
        )
        actions = _SettingsActions.alloc().init()
        actions.dialog = dialog
        alert = Mock()
        alert.init.return_value = alert
        alert_class = Mock()
        alert_class.alloc.return_value = alert
        app = Mock()

        with (
            patch("dictate.settings.NSAlert", alert_class),
            patch("dictate.settings.NSApp", app),
        ):
            _SettingsActions.save_(actions, None)

        self.assertFalse(dialog.accepted)
        self.assertIsNone(dialog.updated_config)
        alert.setInformativeText_.assert_called_once_with("Voice macros, line 2: invalid")
        alert.runModal.assert_called_once_with()
        app.stopModalWithCode_.assert_not_called()

    def test_valid_rules_are_retained_before_dialog_closes(self) -> None:
        updated = AppConfig(language="fr")
        dialog = SimpleNamespace(
            accepted=False,
            updated_config=None,
            _read_config=Mock(return_value=updated),
        )
        actions = _SettingsActions.alloc().init()
        actions.dialog = dialog
        app = Mock()

        with patch("dictate.settings.NSApp", app):
            _SettingsActions.save_(actions, None)

        self.assertTrue(dialog.accepted)
        self.assertEqual(dialog.updated_config, updated)
        app.stopModalWithCode_.assert_called_once_with(1)

    def test_close_button_ends_modal_session(self) -> None:
        actions = _SettingsActions.alloc().init()
        app = Mock()
        app.modalWindow.return_value = object()

        with patch("dictate.settings.NSApp", app):
            _SettingsActions.windowWillClose_(actions, None)

        app.stopModalWithCode_.assert_called_once_with(0)

    def test_close_outside_modal_session_is_ignored(self) -> None:
        actions = _SettingsActions.alloc().init()
        app = Mock()
        app.modalWindow.return_value = None

        with patch("dictate.settings.NSApp", app):
            _SettingsActions.windowWillClose_(actions, None)

        app.stopModalWithCode_.assert_not_called()


def _form(**overrides: object) -> SettingsForm:
    values: dict[str, object] = {
        "engine_title": ENGINE_TITLES["parakeet"],
        "mode_title": "Hold to talk",
        "hotkey_title": "Right Option",
        "language": "en",
        "paste_mode_title": "Clipboard",
        "input_device": "",
        "sounds": True,
        "keep_microphone_open": False,
        "live_preview": False,
        "restore_clipboard": True,
        "voice_commands_enabled": True,
        "inline_voice_commands": False,
        "vocabulary": "",
        "replacements": "",
        "voice_macros": "",
    }
    values.update(overrides)
    return SettingsForm(**values)  # type: ignore[arg-type]


class ConfigFromFormTests(unittest.TestCase):
    def test_maps_every_control_onto_config(self) -> None:
        updated = config_from_form(
            AppConfig(history_size=7),
            _form(
                engine_title=ENGINE_TITLES["whisper"],
                mode_title="Tap to latch, hold to talk",
                hotkey_title="Right Command",
                language=" fr ",
                paste_mode_title="Keystroke",
                sounds=False,
                keep_microphone_open=True,
                restore_clipboard=False,
                voice_commands_enabled=False,
                vocabulary=" kubectl \n\n FastAPI ",
                replacements="cube control => kubectl",
                voice_macros="sign off => Thanks,\\nJ",
            ),
        )

        self.assertEqual(updated.engine, "whisper")
        self.assertEqual(updated.mode, "hybrid")
        self.assertEqual(updated.hotkey, "right_command")
        self.assertEqual(updated.language, "fr")
        self.assertEqual(updated.paste_mode, "keystroke")
        self.assertFalse(updated.sounds)
        self.assertTrue(updated.keep_microphone_open)
        self.assertFalse(updated.restore_clipboard)
        self.assertFalse(updated.voice_commands_enabled)
        self.assertEqual(updated.custom_vocabulary, ("kubectl", "FastAPI"))
        self.assertEqual(updated.replacement_rules[0].output, "kubectl")
        self.assertEqual(updated.voice_macros[0].output, "Thanks,\nJ")
        self.assertEqual(updated.history_size, 7)

    def test_blank_language_falls_back_to_english(self) -> None:
        self.assertEqual(config_from_form(AppConfig(), _form(language="  ")).language, "en")

    def test_unknown_engine_title_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown speech engine"):
            config_from_form(AppConfig(), _form(engine_title="Mystery"))

    def test_invalid_rule_line_is_reported(self) -> None:
        with self.assertRaisesRegex(ValueError, "Replacements, line 1"):
            config_from_form(AppConfig(), _form(replacements="missing delimiter"))

    def test_advanced_numbers_map_onto_config(self) -> None:
        updated = config_from_form(
            AppConfig(),
            _form(
                vad_silence_seconds=" 1.5 ",
                vad_min_speech_seconds="0.4",
                max_recording_seconds="90",
                clipboard_restore_delay_ms="500",
            ),
        )

        self.assertEqual(updated.vad_silence_seconds, 1.5)
        self.assertEqual(updated.vad_min_speech_seconds, 0.4)
        self.assertEqual(updated.max_recording_seconds, 90)
        self.assertEqual(updated.clipboard_restore_delay_ms, 500)

    def test_missing_advanced_numbers_keep_current_values(self) -> None:
        current = AppConfig(vad_silence_seconds=2.0, max_recording_seconds=60)
        updated = config_from_form(current, _form())

        self.assertEqual(updated.vad_silence_seconds, 2.0)
        self.assertEqual(updated.max_recording_seconds, 60)

    def test_non_numeric_and_out_of_range_numbers_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Auto-stop silence must be a number"):
            config_from_form(AppConfig(), _form(vad_silence_seconds="soon"))
        with self.assertRaisesRegex(ValueError, "Maximum recording must be a whole number"):
            config_from_form(AppConfig(), _form(max_recording_seconds="1.5"))
        with self.assertRaisesRegex(ValueError, "clipboard_restore_delay_ms"):
            config_from_form(AppConfig(), _form(clipboard_restore_delay_ms="10"))

    def test_save_button_says_restart_only_for_an_engine_switch(self) -> None:
        config = AppConfig(engine="parakeet")
        self.assertEqual(save_button_title(config, "parakeet"), "Save")
        self.assertEqual(save_button_title(config, "whisper"), "Save & Restart")


class SettingsDialogTests(unittest.TestCase):
    def _dialog(self, config: AppConfig) -> SettingsDialog:
        with patch("dictate.settings.input_device_names", return_value=["USB Mic"]):
            return SettingsDialog(config)

    def test_engine_choice_drives_preview_and_save_label(self) -> None:
        dialog = self._dialog(AppConfig(engine="parakeet", live_preview=True))
        self.assertTrue(dialog.live_preview.isEnabled())
        self.assertEqual(str(dialog.save.title()), "Save")

        dialog.engine.selectItemWithTitle_(ENGINE_TITLES["whisper"])
        dialog._sync_engine_controls()

        self.assertFalse(dialog.live_preview.isEnabled())
        self.assertTrue(dialog.language.isEnabled())
        self.assertEqual(str(dialog.save.title()), "Save & Restart")

    def test_dialog_round_trips_advanced_fields(self) -> None:
        config = AppConfig(vad_silence_seconds=1.25, clipboard_restore_delay_ms=400)
        dialog = self._dialog(config)
        self.assertEqual(str(dialog.vad_silence_seconds.stringValue()), "1.25")

        dialog.max_recording_seconds.setStringValue_("45")
        updated = dialog._read_config()

        self.assertEqual(updated.max_recording_seconds, 45)
        self.assertEqual(updated.vad_silence_seconds, 1.25)
        self.assertEqual(updated.clipboard_restore_delay_ms, 400)
        self.assertEqual(updated, replace(config, max_recording_seconds=45))


class InputDeviceChoiceTests(unittest.TestCase):
    def test_default_and_connected_devices_round_trip(self) -> None:
        available = ["MacBook Air Microphone", "AirPods"]

        titles = input_device_titles("AirPods", available)

        self.assertEqual(titles[0], "System default microphone")
        self.assertEqual(input_device_title("AirPods", available), "AirPods")
        self.assertEqual(input_device_from_title("AirPods"), "AirPods")
        self.assertEqual(input_device_from_title(titles[0]), "")

    def test_unplugged_saved_device_stays_selectable(self) -> None:
        titles = input_device_titles("USB Mic", ["MacBook Air Microphone"])
        selected = input_device_title("USB Mic", ["MacBook Air Microphone"])

        self.assertIn(selected, titles)
        self.assertEqual(selected, "USB Mic (not connected)")
        self.assertEqual(input_device_from_title(selected), "USB Mic")

    def test_form_carries_input_device(self) -> None:
        updated = config_from_form(AppConfig(), _form(input_device="AirPods"))

        self.assertEqual(updated.input_device, "AirPods")


class HotkeyChoiceTests(unittest.TestCase):
    def test_settings_titles_match_listener_keys(self) -> None:
        from dictate.config import SUPPORTED_HOTKEYS
        from dictate.hotkey import HOTKEYS, hotkey_title

        self.assertEqual(tuple(HOTKEY_TITLES), SUPPORTED_HOTKEYS)
        self.assertEqual(tuple(HOTKEYS), SUPPORTED_HOTKEYS)
        for key, title in HOTKEY_TITLES.items():
            self.assertEqual(hotkey_title(key), title)

    def test_unknown_mode_title_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown recording mode"):
            config_from_form(AppConfig(), _form(mode_title="Sometimes"))


class LanguageChoiceTests(unittest.TestCase):
    def test_titles_round_trip_to_codes(self) -> None:
        for code in ("auto", "en", "ja"):
            with self.subTest(code=code):
                self.assertEqual(language_code(language_title(code)), code)

    def test_custom_code_stays_selectable(self) -> None:
        titles = language_titles("sw")

        self.assertIn("Custom (sw)", titles)
        self.assertEqual(language_code("Custom (sw)"), "sw")
        self.assertNotIn("Custom (en)", language_titles("en"))

    def test_only_whisper_uses_language_and_vocabulary(self) -> None:
        self.assertTrue(engine_uses_language("whisper"))
        self.assertFalse(engine_uses_language("parakeet"))

    def test_auto_language_survives_form_mapping(self) -> None:
        updated = config_from_form(
            AppConfig(),
            _form(engine_title=ENGINE_TITLES["whisper"], language="auto"),
        )

        self.assertEqual(updated.language, "auto")


class FakeMenuApp:
    def __init__(self) -> None:
        self.menu = None

    def mainMenu(self) -> object:  # mirrors AppKit naming
        return self.menu

    def setMainMenu_(self, menu: object) -> None:  # mirrors AppKit naming
        self.menu = menu


class EditMenuTests(unittest.TestCase):
    def test_adds_clipboard_shortcuts_once(self) -> None:
        app = FakeMenuApp()

        ensure_edit_menu(app)
        ensure_edit_menu(app)

        titles = [str(item.title()) for item in app.menu.itemArray()]
        self.assertEqual(titles.count("Edit"), 1)
        edit = app.menu.itemWithTitle_("Edit").submenu()
        shortcuts = {
            str(item.action()): str(item.keyEquivalent())
            for item in edit.itemArray()
            if item.action() is not None
        }
        self.assertEqual(shortcuts["copy:"], "c")
        self.assertEqual(shortcuts["paste:"], "v")
        self.assertEqual(shortcuts["selectAll:"], "a")
        self.assertEqual(shortcuts["undo:"], "z")


if __name__ == "__main__":
    unittest.main()


class AppProfileEditorTests(unittest.TestCase):
    def test_parse_and_format_round_trip(self) -> None:
        from dictate.config import AppProfile
        from dictate.settings import format_app_profiles, parse_app_profiles

        text = (
            "com.apple.Terminal: paste=keystroke, space=off\n\n"
            "com.tinyspeck.slackmacgap: inline=on, space=always\n"
            "com.apple.TextEdit:"
        )
        profiles = parse_app_profiles(text)

        self.assertEqual(
            profiles,
            (
                AppProfile("com.apple.Terminal", paste_mode="keystroke", add_leading_space=False),
                AppProfile(
                    "com.tinyspeck.slackmacgap", add_leading_space=True, inline_voice_commands=True
                ),
                AppProfile("com.apple.TextEdit"),
            ),
        )
        self.assertEqual(parse_app_profiles(format_app_profiles(profiles)), profiles)

    def test_toml_only_rules_survive_editing_and_go_with_removed_apps(self) -> None:
        from dictate.config import AppProfile
        from dictate.settings import parse_app_profiles

        rules = (PhraseRule("get pods", "kubectl get pods"),)
        existing = (
            AppProfile("com.apple.Terminal", replacement_rules=rules),
            AppProfile("com.old.App", replacement_rules=rules),
        )

        profiles = parse_app_profiles("com.apple.Terminal: space=off", existing)

        self.assertEqual(len(profiles), 1)
        self.assertEqual(profiles[0].replacement_rules, rules)

    def test_bad_lines_name_the_line(self) -> None:
        from dictate.settings import parse_app_profiles

        for text, message in (
            ("no colon here", "line 1: expected"),
            ("\ncom.x: paste", "line 2: 'paste' needs a value"),
            ("com.x: paste=fax", "unknown option"),
            ("com.x: volume=11", "unknown option"),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, message):
                parse_app_profiles(text)

    def test_form_without_profiles_keeps_them_and_validation_applies(self) -> None:
        from dictate.config import AppProfile

        current = AppConfig(
            app_profiles=(AppProfile("com.apple.Terminal", paste_mode="keystroke"),)
        )
        self.assertEqual(config_from_form(current, _form()).app_profiles, current.app_profiles)
        with self.assertRaisesRegex(ValueError, "more than once"):
            config_from_form(current, _form(app_profiles="com.x:\ncom.x:"))

    def test_dialog_shows_last_app_and_round_trips_profiles(self) -> None:
        from dictate.config import AppProfile

        config = AppConfig(
            app_profiles=(AppProfile("com.apple.Terminal", add_leading_space=False),)
        )
        with patch("dictate.settings.input_device_names", return_value=[]):
            dialog = SettingsDialog(config, last_app="com.apple.Terminal")

        self.assertEqual(str(dialog.app_profiles.string()), "com.apple.Terminal: space=off")
        self.assertEqual(dialog._read_config(), config)
