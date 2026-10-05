from __future__ import annotations

import unicodedata
from dataclasses import dataclass

# Consecutive dictations into the same app within this window are joined with a
# space, so "first part" then "second part" never lands as "first partsecond".
JOIN_WINDOW_SECONDS = 30.0
# Undo only acts on a fresh insertion the user can still see.
UNDO_WINDOW_SECONDS = 60.0


@dataclass(frozen=True)
class Insertion:
    """Exactly what was typed or pasted, and where."""

    text: str
    pid: int | None
    at: float


def spaced(text: str, previous: Insertion | None, pid: int | None, now: float) -> str:
    """Prefix a space when ``text`` continues the previous dictation's sentence."""

    if (
        previous is None
        or pid is None
        or previous.pid != pid
        or now - previous.at > JOIN_WINDOW_SECONDS
        or not previous.text
        or previous.text[-1].isspace()
        or not text
        or not text[0].isalnum()
    ):
        return text
    return " " + text


def _deletes_as_one_backspace(character: str) -> bool:
    """True when one Backspace removes exactly this character in macOS text views."""

    code = ord(character)
    return not (
        code > 0xFFFF  # emoji and other astral characters
        or unicodedata.combining(character)
        or code == 0x200D  # zero-width joiner sequences
        or 0xFE00 <= code <= 0xFE0F  # variation selectors
        or unicodedata.category(character) in {"Cs", "Cc"}
    )


def undo_count(
    insertion: Insertion | None,
    pid: int | None,
    now: float,
) -> tuple[int | None, str]:
    """Backspaces that remove ``insertion``, or None with the reason it is unsafe."""

    if insertion is None:
        return None, "There is no recent dictation to undo."
    if pid is None or insertion.pid != pid:
        return None, "Undo works only in the app where the text was inserted."
    if now - insertion.at > UNDO_WINDOW_SECONDS:
        return None, "The last dictation is too old to undo safely."
    if any(character in "\n\r\t" for character in insertion.text):
        # Editors auto-indent after newlines and tabs, so counts drift.
        return None, "Multi-line dictations cannot be undone automatically."
    if not all(_deletes_as_one_backspace(character) for character in insertion.text):
        return None, "Dictations with emoji or combining marks cannot be undone safely."
    return len(insertion.text), ""
