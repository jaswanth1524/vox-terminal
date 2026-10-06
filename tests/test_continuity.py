from __future__ import annotations

import unittest

from dictate.continuity import (
    JOIN_WINDOW_SECONDS,
    UNDO_WINDOW_SECONDS,
    Insertion,
    spaced,
    undo_count,
)


class SpacingTests(unittest.TestCase):
    def test_joins_consecutive_dictation_in_same_app(self) -> None:
        previous = Insertion("First part.", pid=7, at=100.0)

        self.assertEqual(spaced("Second part", previous, 7, 105.0), " Second part")

    def test_no_space_when_context_differs_or_text_is_punctuation(self) -> None:
        previous = Insertion("word", pid=7, at=100.0)
        cases = [
            ("next", None, 7, 101.0),  # nothing before
            ("next", previous, 8, 101.0),  # another app
            ("next", previous, 7, 100.0 + JOIN_WINDOW_SECONDS + 1),  # too late
            (".", previous, 7, 101.0),  # punctuation command
            ("\n", previous, 7, 101.0),  # new line command
            ("next", Insertion("word ", 7, 100.0), 7, 101.0),  # already spaced
            ("next", previous, None, 101.0),  # frontmost app unknown
        ]
        for text, prev, pid, now in cases:
            with self.subTest(text=text, pid=pid, now=now):
                self.assertEqual(spaced(text, prev, pid, now), text)


class CapitalizationTests(unittest.TestCase):
    def test_lowercases_function_word_continuing_a_sentence(self) -> None:
        previous = Insertion("I went to the store", pid=7, at=100.0)

        self.assertEqual(spaced("And bought milk.", previous, 7, 101.0), " and bought milk.")
        self.assertEqual(spaced("The end.", previous, 7, 101.0), " the end.")

    def test_keeps_capitals_after_sentence_end_and_for_names(self) -> None:
        unfinished = Insertion("we flew to", pid=7, at=100.0)
        finished = Insertion("Done.", pid=7, at=100.0)

        self.assertEqual(spaced("Paris today", unfinished, 7, 101.0), " Paris today")
        self.assertEqual(spaced("I think so", unfinished, 7, 101.0), " I think so")
        self.assertEqual(spaced("And then", finished, 7, 101.0), " And then")


class UndoTests(unittest.TestCase):
    def test_counts_plain_single_line_insertion(self) -> None:
        insertion = Insertion(" café au lait", pid=3, at=10.0)

        self.assertEqual(undo_count(insertion, 3, 20.0), (13, ""))

    def test_refuses_every_unsafe_case(self) -> None:
        cases = {
            "no recent dictation": (None, 3, 10.0),
            "only in the app": (Insertion("hi", 3, 10.0), 4, 11.0),
            "too old": (Insertion("hi", 3, 10.0), 3, 10.0 + UNDO_WINDOW_SECONDS + 1),
            "Multi-line": (Insertion("one\ntwo", 3, 10.0), 3, 11.0),
            "emoji": (Insertion("nice 😀", 3, 10.0), 3, 11.0),
            "combining": (Insertion("café", 3, 10.0), 3, 11.0),
        }
        for reason, (insertion, pid, now) in cases.items():
            with self.subTest(reason=reason):
                count, message = undo_count(insertion, pid, now)
                self.assertIsNone(count)
                self.assertTrue(message)


if __name__ == "__main__":
    unittest.main()
