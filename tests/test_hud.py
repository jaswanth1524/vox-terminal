from __future__ import annotations

import unittest

from dictate.hud import LEVEL_BARS, LEVEL_FULL_SCALE, level_bar, preview_tail


class HudHelperTests(unittest.TestCase):
    def test_preview_tail_keeps_the_end_of_long_text(self) -> None:
        self.assertEqual(preview_tail("short  text\nhere"), "short text here")
        tail = preview_tail("word " * 100, limit=20)
        self.assertTrue(tail.startswith("…"))
        self.assertLessEqual(len(tail), 20)

    def test_level_bar_is_monotonic_and_clamped(self) -> None:
        levels = [0.0, 0.001, 0.01, 0.05, LEVEL_FULL_SCALE, 1.0]
        bars = [LEVEL_BARS.index(level_bar(level)) for level in levels]

        self.assertEqual(bars, sorted(bars))
        self.assertEqual(level_bar(0.0), LEVEL_BARS[0])
        self.assertEqual(level_bar(5.0), LEVEL_BARS[-1])
        self.assertEqual(level_bar(-1.0), LEVEL_BARS[0])


if __name__ == "__main__":
    unittest.main()
