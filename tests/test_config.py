from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dictate.config import (
    CONFIG_VERSION,
    MAX_NORMALIZED_SPOKEN_PHRASE_LENGTH,
    AppConfig,
    PhraseRule,
    as_toml,
    load_config,
    recover_config,
    save_config,
)


class ConfigTests(unittest.TestCase):
    def test_save_config_round_trips_all_editable_values(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "nested" / "config.toml"
            config = AppConfig(
                mode="toggle",
                language="fr",
                sounds=False,
                initial_prompt='Say "bonjour"',
                custom_vocabulary=("Vox Terminal", "café"),
                voice_commands_enabled=False,
                replacement_rules=(
                    PhraseRule(spoken="cube control", output=' kubectl "get"\\path\n'),
                ),
                voice_macros=(PhraseRule(spoken="signature", output="Best,\nJaswanth"),),
            )

            save_config(config, path)

            self.assertEqual(load_config(path), config)
            self.assertFalse(any(path.parent.glob("*.tmp")))

            saved = path.read_text(encoding="utf-8")
            self.assertIn(
                'replacement_rules = [{ spoken = "cube control", '
                'output = " kubectl \\"get\\"\\\\path\\n" }]',
                saved,
            )

    def test_loads_phrase_rules_as_tuples_and_trims_only_spoken_edges(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text(
                "\n".join(
                    [
                        'replacement_rules = [{ spoken = "  Cube   Control  ", '
                        'output = "  kubectl\\n" }]',
                        'voice_macros = [{ spoken = "  sign off  ", output = " Best, " }]',
                    ]
                ),
                encoding="utf-8",
            )

            config = load_config(path)

        self.assertEqual(
            config.replacement_rules,
            (PhraseRule(spoken="Cube   Control", output="  kubectl\n"),),
        )
        self.assertEqual(
            config.voice_macros,
            (PhraseRule(spoken="sign off", output=" Best, "),),
        )

    def test_rejects_invalid_phrase_rule_toml(self) -> None:
        invalid_configs = (
            ('replacement_rules = "cube control"', "replacement_rules"),
            ('replacement_rules = ["cube control"]', "inline table"),
            ('replacement_rules = [{ spoken = "cube control" }]', "missing output"),
            (
                'replacement_rules = [{ spoken = "cube control", output = "x", extra = "y" }]',
                "unknown extra",
            ),
            ('replacement_rules = [{ spoken = " ", output = "x" }]', "spoken"),
            ('replacement_rules = [{ spoken = "cube control", output = "" }]', "output"),
            ('replacement_rules = [{ spoken = 1, output = "x" }]', "spoken"),
            ('voice_macros = [{ spoken = "sign off", output = 1 }]', "output"),
            ('voice_macros = [{ spoken = "bad => phrase", output = "x" }]', "cannot"),
            ('voice_macros = [{ spoken = "bad\\nphrase", output = "x" }]', "cannot"),
            ('voice_macros = [{ spoken = "!", output = "x" }]', "letter or number"),
            ('replacement_rules = [{ spoken = "!!!", output = "x" }]', "letter or number"),
        )
        for source, message in invalid_configs:
            with self.subTest(source=source), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "config.toml"
                path.write_text(source, encoding="utf-8")

                with self.assertRaisesRegex(ValueError, message):
                    load_config(path)

    def test_rejects_too_many_phrase_rules(self) -> None:
        config = AppConfig(
            replacement_rules=tuple(
                PhraseRule(spoken=f"phrase {index}", output=str(index)) for index in range(101)
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"

            with self.assertRaisesRegex(ValueError, "at most 100"):
                save_config(config, path)
            self.assertFalse(path.exists())

    def test_rejects_normalized_duplicate_replacement_phrases(self) -> None:
        config = AppConfig(
            replacement_rules=(
                PhraseRule(spoken="Cube   Control", output="kubectl"),
                PhraseRule(spoken="  cube control ", output="other"),
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            with self.assertRaisesRegex(ValueError, "duplicate spoken phrase"):
                save_config(config, path)

    def test_rejects_canonically_equivalent_duplicate_phrases(self) -> None:
        config = AppConfig(
            replacement_rules=(
                PhraseRule(spoken="café", output="first"),
                PhraseRule(spoken="cafe\N{COMBINING ACUTE ACCENT}", output="second"),
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            with self.assertRaisesRegex(ValueError, "duplicate spoken phrase"):
                save_config(config, path)

    def test_spoken_phrase_limit_uses_canonical_normalized_length(self) -> None:
        decomposed_character = "e\N{COMBINING ACUTE ACCENT}"
        repeats_at_limit = MAX_NORMALIZED_SPOKEN_PHRASE_LENGTH // len(decomposed_character)
        at_limit = PhraseRule(
            spoken=decomposed_character * repeats_at_limit,
            output="accepted",
        )
        over_limit = PhraseRule(
            spoken=decomposed_character * (repeats_at_limit + 1),
            output="rejected",
        )
        with tempfile.TemporaryDirectory() as tmp:
            accepted_path = Path(tmp) / "accepted.toml"
            save_config(AppConfig(replacement_rules=(at_limit,)), accepted_path)
            self.assertEqual(load_config(accepted_path).replacement_rules, (at_limit,))

            with self.assertRaisesRegex(ValueError, "at most 128 normalized characters"):
                save_config(
                    AppConfig(replacement_rules=(over_limit,)),
                    Path(tmp) / "rejected.toml",
                )

    def test_macro_duplicate_normalization_ignores_sentence_punctuation(self) -> None:
        config = AppConfig(
            voice_macros=(
                PhraseRule(spoken="Ship it!", output="first"),
                PhraseRule(spoken="  ship IT, ", output="second"),
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            with self.assertRaisesRegex(ValueError, "duplicate spoken phrase"):
                save_config(config, path)

    def test_old_config_loads_with_voice_rule_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text(
                "\n".join(
                    [
                        'engine = "whisper"',
                        'custom_vocabulary = [" Claude Code ", "kubectl"]',
                    ]
                ),
                encoding="utf-8",
            )

            config = load_config(path)

        self.assertEqual(config.engine, "whisper")
        self.assertEqual(config.custom_vocabulary, ("Claude Code", "kubectl"))
        self.assertTrue(config.voice_commands_enabled)
        self.assertEqual(config.replacement_rules, ())
        self.assertEqual(config.voice_macros, ())

    def test_allows_toggle_and_keystroke_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text(
                "\n".join(
                    [
                        'mode = "toggle"',
                        'paste_mode = "keystroke"',
                    ]
                ),
                encoding="utf-8",
            )
            config = load_config(path)

        self.assertEqual(config.mode, "toggle")
        self.assertEqual(config.paste_mode, "keystroke")

    def test_rejects_unknown_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text('unexpected = "value"', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unknown config"):
                load_config(path)

    def test_lenient_load_ignores_keys_from_other_versions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text('mode = "toggle"\nfuture_setting = 1\n', encoding="utf-8")
            with self.assertLogs(level="WARNING") as logs:
                config = load_config(path, strict=False)

        self.assertEqual(config.mode, "toggle")
        self.assertIn("future_setting", "\n".join(logs.output))

    def test_save_backs_up_config_with_unknown_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            original = 'mode = "toggle"\nfuture_setting = 1\n'
            path.write_text(original, encoding="utf-8")
            with self.assertLogs(level="WARNING"):
                save_config(AppConfig(), path)

            backup = path.with_name("config.toml.bak")
            self.assertEqual(backup.read_text(encoding="utf-8"), original)
            self.assertNotIn("future_setting", path.read_text(encoding="utf-8"))

    def test_save_skips_backup_for_known_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text('mode = "toggle"\n', encoding="utf-8")
            save_config(AppConfig(), path)

            self.assertFalse(path.with_name("config.toml.bak").exists())

    def test_repeated_saves_never_back_up_versioned_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            save_config(AppConfig(), path)
            save_config(AppConfig(mode="toggle"), path)

            self.assertIn(f"config_version = {CONFIG_VERSION}", path.read_text("utf-8"))
            self.assertFalse(path.with_name("config.toml.bak").exists())
            self.assertEqual(load_config(path).mode, "toggle")

    def test_rejects_wrong_value_types(self) -> None:
        cases = {
            'sounds = "yes"': "sounds must be bool",
            'history_size = "20"': "history_size must be int",
            "parakeet_beam_size = 2.5": "parakeet_beam_size must be int",
            "min_recording_ms = true": "min_recording_ms must be int",
            "language = 3": "language must be str",
        }
        for text, message in cases.items():
            with self.subTest(text=text), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "config.toml"
                path.write_text(text, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    load_config(path)

    def test_float_settings_accept_integers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text("vad_silence_seconds = 2", encoding="utf-8")

            self.assertEqual(load_config(path).vad_silence_seconds, 2)

    def test_newer_config_version_loads_with_warning(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text(
                f'config_version = {CONFIG_VERSION + 1}\nmode = "toggle"\n',
                encoding="utf-8",
            )
            with self.assertLogs(level="WARNING"):
                config = load_config(path)

        self.assertEqual(config.mode, "toggle")

    def test_rejects_invalid_config_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text('config_version = "one"', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "config_version"):
                load_config(path)

    def test_recover_sets_aside_broken_file_and_uses_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text("mode = [unterminated", encoding="utf-8")
            with self.assertLogs(level="ERROR"):
                config, message = recover_config(path)

            backups = list(Path(tmp).glob("config.toml.bad-*"))
            self.assertEqual(config, AppConfig())
            self.assertFalse(path.exists())
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text("utf-8"), "mode = [unterminated")
            self.assertIn(str(backups[0]), message or "")

    def test_recover_returns_valid_config_without_message(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text('mode = "toggle"', encoding="utf-8")

            config, message = recover_config(path)

        self.assertEqual(config.mode, "toggle")
        self.assertIsNone(message)

    def test_accepts_supported_hotkeys_and_hybrid_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text('hotkey = "f13"\nmode = "hybrid"\n', encoding="utf-8")

            config = load_config(path)

        self.assertEqual((config.hotkey, config.mode), ("f13", "hybrid"))

    def test_validates_clipboard_restore_delay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text("clipboard_restore_delay_ms = 750", encoding="utf-8")
            self.assertEqual(load_config(path).clipboard_restore_delay_ms, 750)
            path.write_text("clipboard_restore_delay_ms = 10", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "clipboard_restore_delay_ms"):
                load_config(path)

    def test_rejects_unknown_hotkey(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text('hotkey = "caps_lock"', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hotkey must be one of"):
                load_config(path)

    def test_example_includes_phase_2_controls(self) -> None:
        example = as_toml(AppConfig())
        self.assertIn('mode = "hold"', example)
        self.assertIn('engine = "parakeet"', example)
        self.assertIn('paste_mode = "clipboard"', example)
        self.assertIn('parakeet_model = "mlx-community/parakeet-tdt-0.6b-v2"', example)
        self.assertIn("parakeet_beam_size = 2", example)
        self.assertIn("parakeet_quantization_bits = 3", example)
        self.assertIn("max_recording_seconds = 120", example)
        self.assertIn("history_size = 20", example)
        self.assertIn("vad_auto_stop = true", example)
        self.assertIn("vad_silence_seconds = 1.0", example)
        self.assertIn("voice_commands_enabled = true", example)

    def test_builds_whisper_prompt_from_initial_prompt_and_vocabulary(self) -> None:
        config = AppConfig(
            initial_prompt="Use terminal words.",
            custom_vocabulary=("Claude Code", "kubectl"),
        )

        self.assertEqual(
            config.whisper_initial_prompt,
            "Use terminal words. Vocabulary hints: Claude Code, kubectl.",
        )

    def test_loads_custom_vocabulary_from_toml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text(
                'custom_vocabulary = ["Claude Code", "FastAPI"]',
                encoding="utf-8",
            )
            config = load_config(path)

        self.assertEqual(config.custom_vocabulary, ("Claude Code", "FastAPI"))

    def test_new_install_defaults_to_fast_english_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(Path(tmp) / "missing.toml")

        self.assertEqual(config.engine, "parakeet")
        self.assertEqual(config.parakeet_beam_size, 2)

    def test_explicit_whisper_configuration_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text('engine = "whisper"', encoding="utf-8")

            config = load_config(path)

        self.assertEqual(config.engine, "whisper")

    def test_rejects_non_list_custom_vocabulary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text('custom_vocabulary = "Claude Code"', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "custom_vocabulary"):
                load_config(path)

    def test_rejects_invalid_vad_timings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text("vad_silence_seconds = 0", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "vad_silence_seconds"):
                load_config(path)

    def test_rejects_invalid_parakeet_quantization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.toml"
            path.write_text("parakeet_quantization_bits = 2", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "parakeet_quantization_bits"):
                load_config(path)


if __name__ == "__main__":
    unittest.main()


class KeyActionConfigTests(unittest.TestCase):
    def test_split_key_actions(self) -> None:
        from dictate.config import split_key_actions

        self.assertEqual(split_key_actions("Thanks{return}"), ("Thanks", ("return",)))
        self.assertEqual(split_key_actions("{Enter}"), ("", ("return",)))
        self.assertEqual(split_key_actions("a{tab}{return} "), ("a", ("tab", "return")))
        self.assertEqual(split_key_actions("plain"), ("plain", ()))
        self.assertEqual(split_key_actions("{braces} stay"), ("{braces} stay", ()))

    def test_keys_are_only_allowed_at_the_end(self) -> None:
        from dictate.config import AppConfig, PhraseRule, validate_config

        validate_config(AppConfig(voice_macros=(PhraseRule("send", "ok{return}"),)))
        with self.assertRaisesRegex(ValueError, "only at the end"):
            validate_config(AppConfig(voice_macros=(PhraseRule("bad", "a{return}b"),)))


class AppProfileConfigTests(unittest.TestCase):
    TOML = """
paste_mode = "clipboard"
replacement_rules = [{ spoken = "cube control", output = "kubectl" }]

[app_profiles."com.apple.Terminal"]
paste_mode = "keystroke"
add_leading_space = false
replacement_rules = [{ spoken = "get pods", output = "kubectl get pods" }]

[app_profiles."com.tinyspeck.slackmacgap"]
inline_voice_commands = true
"""

    def _load(self, text: str) -> object:
        from dictate.config import load_config

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.toml"
            path.write_text(text, encoding="utf-8")
            return load_config(path)

    def test_profiles_load_and_round_trip_through_toml(self) -> None:
        from dictate.config import AppProfile, PhraseRule, as_toml, load_config

        config = self._load(self.TOML)
        terminal = config.profile_for("com.apple.Terminal")  # type: ignore[attr-defined]
        self.assertEqual(
            terminal,
            AppProfile(
                "com.apple.Terminal",
                paste_mode="keystroke",
                add_leading_space=False,
                replacement_rules=(PhraseRule("get pods", "kubectl get pods"),),
            ),
        )
        slack = config.profile_for("com.tinyspeck.slackmacgap")  # type: ignore[attr-defined]
        self.assertTrue(slack.inline_voice_commands)  # type: ignore[union-attr]
        self.assertIsNone(slack.paste_mode)  # type: ignore[union-attr]
        self.assertIsNone(config.profile_for("com.other"))  # type: ignore[attr-defined]
        self.assertIsNone(config.profile_for(None))  # type: ignore[attr-defined]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "config.toml"
            path.write_text(as_toml(config), encoding="utf-8")  # type: ignore[arg-type]
            self.assertEqual(load_config(path), config)

    def test_configs_without_profiles_are_unchanged(self) -> None:
        from dictate.config import AppConfig, as_toml

        self.assertNotIn("app_profiles", as_toml(AppConfig()))
        self.assertEqual(self._load('paste_mode = "keystroke"\n').app_profiles, ())  # type: ignore[attr-defined]

    def test_invalid_profiles_are_rejected(self) -> None:
        cases = {
            '[app_profiles."com.x"]\npaste_mode = "fax"\n': "paste_mode",
            '[app_profiles."com.x"]\ncolor = "red"\n': "unknown key",
            '[app_profiles."com.x"]\nadd_leading_space = 1\n': "true or false",
            '[app_profiles."bad id"]\npaste_mode = "keystroke"\n': "bundle id",
            '[app_profiles."com.x"]\nreplacement_rules = [{ spoken = "a", output = "b{return}c" }]\n': (
                "only at the end"
            ),
            "app_profiles = 3\n": "table",
        }
        for text, message in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self._load(text)
