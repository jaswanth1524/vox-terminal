from __future__ import annotations

import unittest

import numpy as np

from dictate.config import PhraseRule
from dictate.postprocess import TranscriptPostprocessor, clean_transcript, voiced_seconds


class PostprocessTests(unittest.TestCase):
    def test_strips_surrounding_whitespace(self) -> None:
        self.assertEqual(clean_transcript("  hello world  "), "hello world")

    def test_never_leaves_trailing_newline(self) -> None:
        cleaned = clean_transcript("run tests\n")
        self.assertEqual(cleaned, "run tests")
        self.assertFalse(cleaned.endswith("\n"))

    def test_filters_known_silence_hallucination(self) -> None:
        self.assertEqual(clean_transcript(" Thanks for watching! "), "")

    def test_filters_near_zero_rms(self) -> None:
        self.assertEqual(clean_transcript("hello", rms=0.0001), "")

    def test_keeps_text_above_rms_threshold(self) -> None:
        self.assertEqual(clean_transcript("hello", rms=0.01), "hello")


class TranscriptPostprocessorTests(unittest.TestCase):
    def test_applies_replacements_case_insensitively_at_phrase_boundaries(self) -> None:
        processor = TranscriptPostprocessor(
            replacement_rules=(
                PhraseRule("cube control", "kubectl"),
                PhraseRule("fast API", "FastAPI"),
            )
        )

        self.assertEqual(
            processor.process("Run CUBE   CONTROL with fast api."),
            "Run kubectl with FastAPI.",
        )
        self.assertEqual(processor.process("prefast apiary"), "prefast apiary")

    def test_longest_replacement_wins(self) -> None:
        processor = TranscriptPostprocessor(
            replacement_rules=(
                PhraseRule("visual studio", "VS"),
                PhraseRule("visual studio code", "VS Code"),
            )
        )

        self.assertEqual(processor.process("Open Visual Studio Code"), "Open VS Code")

    def test_safe_builtin_commands_require_the_complete_utterance(self) -> None:
        processor = TranscriptPostprocessor()

        self.assertEqual(processor.process("New paragraph."), "\n\n")
        self.assertEqual(processor.process("add a new paragraph"), "add a new paragraph")
        self.assertEqual(processor.process("question mark?"), "?")

    def test_custom_macro_overrides_builtin_and_skips_replacements(self) -> None:
        processor = TranscriptPostprocessor(
            replacement_rules=(PhraseRule("cube control", "kubectl"),),
            voice_macros=(PhraseRule("new line", "cube control"),),
        )

        self.assertEqual(processor.process("New line."), "cube control")

    def test_literal_prefix_bypasses_commands_and_replacements(self) -> None:
        processor = TranscriptPostprocessor(
            replacement_rules=(PhraseRule("cube control", "kubectl"),)
        )

        self.assertEqual(processor.process("literal new paragraph"), "new paragraph")
        self.assertEqual(processor.process("Literal cube control"), "cube control")

    def test_commands_can_be_disabled_without_disabling_replacements(self) -> None:
        processor = TranscriptPostprocessor(
            replacement_rules=(PhraseRule("cube control", "kubectl"),),
            voice_macros=(PhraseRule("insert tool", "kubectl"),),
            voice_commands_enabled=False,
        )

        self.assertEqual(processor.process("new line"), "new line")
        self.assertEqual(processor.process("insert tool"), "insert tool")
        self.assertEqual(processor.process("run cube control"), "run kubectl")

    def test_silence_filter_runs_before_rules(self) -> None:
        processor = TranscriptPostprocessor(voice_macros=(PhraseRule("thank you", "not silence"),))

        self.assertEqual(processor.process("thank you"), "")
        self.assertEqual(processor.process("new paragraph", rms=0.0001), "")

    def test_unicode_spoken_phrase_preserves_exact_output(self) -> None:
        processor = TranscriptPostprocessor(
            replacement_rules=(PhraseRule("café tool", "CAFÉ_TOOL"),)
        )

        self.assertEqual(processor.process("Use Café Tool"), "Use CAFÉ_TOOL")

    def test_unicode_casefold_expansion_maps_back_to_original_span(self) -> None:
        processor = TranscriptPostprocessor(replacement_rules=(PhraseRule("strasse", "street"),))

        self.assertEqual(processor.process("Die Straße ist offen"), "Die street ist offen")

    def test_dotted_and_dotless_i_do_not_crash_or_false_match(self) -> None:
        processor = TranscriptPostprocessor(replacement_rules=(PhraseRule("i", "LATIN_I"),))

        self.assertEqual(processor.process("ı İ i"), "ı İ LATIN_I")

    def test_unicode_word_boundaries_include_combining_marks(self) -> None:
        decomposed_cafe = "cafe\N{COMBINING ACUTE ACCENT}"
        processor = TranscriptPostprocessor(
            replacement_rules=(
                PhraseRule("İ", "LETTER"),
                PhraseRule("cafe", "PLAIN"),
            )
        )

        self.assertEqual(processor.process("İstanbul İ"), "İstanbul LETTER")
        self.assertEqual(processor.process(decomposed_cafe), decomposed_cafe)

    def test_canonically_equivalent_phrase_matches(self) -> None:
        processor = TranscriptPostprocessor(replacement_rules=(PhraseRule("café", "COFFEE"),))

        self.assertEqual(
            processor.process("cafe\N{COMBINING ACUTE ACCENT}"),
            "COFFEE",
        )

    def test_literal_prefix_uses_explicit_casefolding(self) -> None:
        processor = TranscriptPostprocessor(
            replacement_rules=(PhraseRule("cube control", "kubectl"),)
        )

        self.assertEqual(processor.process("LITERAL cube control"), "cube control")
        self.assertEqual(
            processor.process("lıteral cube control"),
            "lıteral kubectl",
        )

    def test_invalid_punctuation_only_rules_are_inert(self) -> None:
        processor = TranscriptPostprocessor(
            replacement_rules=(PhraseRule("!!!", "replacement"),),
            voice_macros=(PhraseRule("!", "macro"),),
        )

        self.assertEqual(processor.process("!!!"), "!!!")
        self.assertEqual(processor.process("???"), "???")

    def test_longest_match_wins_across_different_boundary_shapes(self) -> None:
        processor = TranscriptPostprocessor(
            replacement_rules=(
                PhraseRule("c", "short"),
                PhraseRule("c++", "long"),
                PhraseRule("zzzzzzzz", "other"),
            )
        )

        self.assertEqual(processor.process("use c++ here"), "use long here")


class UndoCommandTests(unittest.TestCase):
    def test_recognizes_undo_phrases_only_when_commands_enabled(self) -> None:
        processor = TranscriptPostprocessor()

        self.assertTrue(processor.undo_requested("Delete that."))
        self.assertTrue(processor.undo_requested("scratch that"))
        self.assertFalse(processor.undo_requested("please delete that file"))
        self.assertFalse(
            TranscriptPostprocessor(voice_commands_enabled=False).undo_requested("delete that")
        )

    def test_user_macro_overrides_undo_phrase(self) -> None:
        processor = TranscriptPostprocessor(
            voice_macros=(PhraseRule("delete that", "rm -rf build"),)
        )

        self.assertFalse(processor.undo_requested("delete that"))
        self.assertEqual(processor.process("delete that"), "rm -rf build")


class SpeechAwareFilterTests(unittest.TestCase):
    def test_spoken_thanks_survives_when_speech_detected(self) -> None:
        self.assertEqual(clean_transcript("Thank you.", speech_detected=True), "Thank you.")
        self.assertEqual(
            TranscriptPostprocessor().process("Thanks.", speech_detected=True),
            "Thanks.",
        )

    def test_hallucinations_dropped_without_speech(self) -> None:
        self.assertEqual(clean_transcript("Thank you.", speech_detected=False), "")
        self.assertEqual(clean_transcript("Thank you."), "")

    def test_bare_punctuation_dropped_even_with_speech(self) -> None:
        for text in ("", ".", "...", " . "):
            with self.subTest(text=text):
                self.assertEqual(clean_transcript(text, speech_detected=True), "")

    def test_voiced_seconds_counts_sustained_loud_frames(self) -> None:
        rate = 16_000
        silence = np.zeros(rate, dtype=np.float32)
        speech = (0.05 * np.sin(np.arange(rate // 2) * 0.3)).astype(np.float32)
        click = np.full(320, 0.5, dtype=np.float32)

        self.assertEqual(voiced_seconds(silence, rate), 0.0)
        self.assertAlmostEqual(
            voiced_seconds(np.concatenate([silence, speech, silence]), rate), 0.5, places=2
        )
        self.assertAlmostEqual(
            voiced_seconds(np.concatenate([silence, click, silence]), rate), 0.02, places=3
        )
        self.assertEqual(voiced_seconds(np.zeros(10, dtype=np.float32), rate), 0.0)


class QuietSpeechTests(unittest.TestCase):
    def test_low_average_with_detected_speech_is_kept(self) -> None:
        self.assertEqual(clean_transcript("ship it", rms=0.001, speech_detected=True), "ship it")
        self.assertEqual(clean_transcript("ship it", rms=0.001), "")


class InlinePunctuationTests(unittest.TestCase):
    def test_spoken_punctuation_inside_sentences(self) -> None:
        processor = TranscriptPostprocessor(inline_commands=True)

        self.assertEqual(processor.process("Hello comma world period"), "Hello, world.")
        self.assertEqual(
            processor.process("Is it ready question mark Yes exclamation mark"),
            "Is it ready? Yes!",
        )
        self.assertEqual(processor.process("Hello, comma, world."), "Hello, world.")
        self.assertEqual(processor.process("note colon buy milk"), "note: buy milk")

    def test_off_by_default_and_with_commands_disabled(self) -> None:
        text = "Hello comma world period"

        self.assertEqual(TranscriptPostprocessor().process(text), text)
        off = TranscriptPostprocessor(inline_commands=True, voice_commands_enabled=False)
        self.assertEqual(off.process(text), text)

    def test_literal_prefix_bypasses_inline_commands(self) -> None:
        processor = TranscriptPostprocessor(inline_commands=True)

        self.assertEqual(processor.process("literal hello comma"), "hello comma")


if __name__ == "__main__":
    unittest.main()


class InlineCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.processor = TranscriptPostprocessor(inline_commands=True)

    def test_layout_brackets_and_quotes(self) -> None:
        cases = {
            "Hello comma world new line next": "Hello, world\nnext",
            "Note colon buy milk new paragraph Done period": "Note: buy milk\n\nDone.",
            "I said open quote hi close quote and left": 'I said "hi" and left',
            "call me open paren maybe close paren": "call me (maybe)",
            "Hello. New line. Next.": "Hello.\nNext.",
            "wait ellipsis okay": "wait... okay",
            "Hello new-line world": "Hello\nworld",
        }
        for spoken, expected in cases.items():
            with self.subTest(spoken=spoken):
                self.assertEqual(self.processor.process(spoken), expected)

    def test_joining_and_case_commands(self) -> None:
        self.assertEqual(self.processor.process("e hyphen mail"), "e-mail")
        self.assertEqual(self.processor.process("foo no space bar"), "foobar")
        self.assertEqual(self.processor.process("this dash that"), "this — that")
        self.assertEqual(self.processor.process("all caps nasa launched"), "NASA launched")
        self.assertEqual(self.processor.process("say capitalize vox now"), "say Vox now")

    def test_words_containing_commands_are_untouched(self) -> None:
        self.assertEqual(self.processor.process("commas and periods"), "commas and periods")

    def test_new_whole_utterance_commands(self) -> None:
        processor = TranscriptPostprocessor()
        self.assertEqual(processor.process("Open paren."), "(")
        self.assertEqual(processor.process("Dash"), "—")
