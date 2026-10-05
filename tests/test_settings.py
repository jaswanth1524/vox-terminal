from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from dictate.config import AppConfig, PhraseRule
from dictate.settings import (
    ENGINE_TITLES,
    SettingsForm,
    _SettingsActions,
    config_from_form,
    engine_uses_language,
    ensure_edit_menu,
    format_phrase_rules,
    language_code,
    language_title,
    language_titles,
    parse_phrase_rules,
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
            with self.subTest(expected_error=expected_error), self.assertRaisesRegex(
                ValueError,
                rf"Voice macros, line 2: .*{expected_error}",
            ):
                parse_phrase_rules(f"\n{invalid_rule}", "Voice macros")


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
        alert.setInformativeText_.assert_called_once_with(
            "Voice macros, line 2: invalid"
        )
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
        "mode_title": "Hold",
        "language": "en",
        "paste_mode_title": "Clipboard",
        "sounds": True,
        "restore_clipboard": True,
        "voice_commands_enabled": True,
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
                mode_title="Toggle",
                language=" fr ",
                paste_mode_title="Keystroke",
                sounds=False,
                restore_clipboard=False,
                voice_commands_enabled=False,
                vocabulary=" kubectl \n\n FastAPI ",
                replacements="cube control => kubectl",
                voice_macros="sign off => Thanks,\\nJ",
            ),
        )

        self.assertEqual(updated.engine, "whisper")
        self.assertEqual(updated.mode, "toggle")
        self.assertEqual(updated.language, "fr")
        self.assertEqual(updated.paste_mode, "keystroke")
        self.assertFalse(updated.sounds)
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
