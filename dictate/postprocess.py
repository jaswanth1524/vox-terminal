from __future__ import annotations

import re
import unicodedata
from collections import deque
from collections.abc import Iterable

import numpy as np

from .config import PhraseRule

# Bare punctuation is never a real dictation, with or without speech.
EMPTY_TRANSCRIPTS = {"", ".", "..."}
# Phrases ASR models emit for silence or noise. They are only discarded when the
# audio shows no sustained speech, so saying "Thank you." still pastes it.
KNOWN_SILENCE_HALLUCINATIONS = {
    "",
    ".",
    "...",
    "thank you",
    "thank you.",
    "thanks",
    "thanks.",
    "thanks for watching",
    "thanks for watching!",
    "you",
}

BUILTIN_VOICE_COMMANDS = (
    PhraseRule("new line", "\n"),
    PhraseRule("new paragraph", "\n\n"),
    PhraseRule("tab", "\t"),
    PhraseRule("open quote", '"'),
    PhraseRule("close quote", '"'),
    PhraseRule("period", "."),
    PhraseRule("comma", ","),
    PhraseRule("question mark", "?"),
    PhraseRule("exclamation mark", "!"),
    PhraseRule("colon", ":"),
    PhraseRule("semicolon", ";"),
)

# Spoken alone, these remove the previous dictation instead of inserting text.
UNDO_COMMANDS = frozenset({"delete that", "scratch that", "undo that"})
# Spoken punctuation recognized inside a sentence when inline commands are on.
INLINE_PUNCTUATION = {
    "question mark": "?",
    "exclamation mark": "!",
    "exclamation point": "!",
    "semicolon": ";",
    "comma": ",",
    "period": ".",
    "colon": ":",
}
_INLINE_PATTERN = re.compile(
    r"[,;]?\s*\b(" + "|".join(re.escape(w) for w in INLINE_PUNCTUATION) + r")\b[.,!?]?",
    re.IGNORECASE,
)
_COMMAND_TRAILING_PUNCTUATION = ".,!?"
_LITERAL_PREFIX = re.compile(r"^(\S+)\s+(.+)$", re.DOTALL)


# A voiced frame is this many times louder than the silence threshold.
VOICED_FRAME_RMS_FACTOR = 5.0
VOICED_FRAME_SECONDS = 0.02


def voiced_seconds(
    audio: np.ndarray,
    sample_rate: int,
    *,
    silence_rms_threshold: float = 0.002,
) -> float:
    """Total duration of 20 ms frames clearly louder than background noise."""

    frame, voiced = _voiced_frames(
        audio, sample_rate, silence_rms_threshold * VOICED_FRAME_RMS_FACTOR
    )
    return int(np.count_nonzero(voiced)) * frame / sample_rate if frame else 0.0


def voiced_span(
    audio: np.ndarray,
    sample_rate: int,
    *,
    voiced_rms: float,
) -> tuple[int, int] | None:
    """Sample range from the first to the last voiced 20 ms frame, or None."""

    frame, voiced = _voiced_frames(audio, sample_rate, voiced_rms)
    indexes = np.flatnonzero(voiced)
    if not frame or indexes.size == 0:
        return None
    return int(indexes[0]) * frame, int(indexes[-1] + 1) * frame


def _voiced_frames(
    audio: np.ndarray, sample_rate: int, voiced_rms: float
) -> tuple[int, np.ndarray]:
    frame = max(1, int(sample_rate * VOICED_FRAME_SECONDS))
    usable = (audio.size // frame) * frame
    if usable == 0 or sample_rate <= 0:
        return 0, np.zeros(0, dtype=bool)
    # Square in the input precision (float32 from the recorder) and only
    # accumulate in float64, instead of copying the whole recording to float64.
    frames = audio[:usable].reshape(-1, frame)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1, dtype=np.float64))
    return frame, frame_rms > voiced_rms


def clean_transcript(
    transcript: str | None,
    *,
    rms: float | None = None,
    silence_rms_threshold: float = 0.002,
    speech_detected: bool | None = None,
) -> str:
    # A long, mostly silent toggle recording can average below the threshold even
    # though it contains real speech; only trust the average when no speech was found.
    if rms is not None and rms <= silence_rms_threshold and not speech_detected:
        return ""
    if transcript is None:
        return ""

    cleaned = transcript.strip().rstrip("\r\n")
    if speech_detected:
        if _normalize_hallucination(cleaned) in EMPTY_TRANSCRIPTS:
            return ""
        return cleaned
    if _is_known_silence_hallucination(cleaned):
        return ""
    return cleaned


class TranscriptPostprocessor:
    """Apply deterministic local commands and pronunciation corrections."""

    def __init__(
        self,
        *,
        replacement_rules: Iterable[PhraseRule] = (),
        voice_macros: Iterable[PhraseRule] = (),
        voice_commands_enabled: bool = True,
        inline_commands: bool = False,
    ) -> None:
        self.voice_commands_enabled = voice_commands_enabled
        self.inline_commands = inline_commands
        self._commands = {
            _normalize_command(rule.spoken): rule.output for rule in BUILTIN_VOICE_COMMANDS
        }
        # User macros intentionally override safe built-ins.
        for rule in voice_macros:
            normalized = _normalize_command(rule.spoken)
            if _contains_letter_or_number(normalized):
                self._commands[normalized] = rule.output
        self._replacement_trie = _build_replacement_trie(replacement_rules)

    def undo_requested(self, transcript: str | None) -> bool:
        """True for "delete that" style commands, unless a user macro claims them."""

        if not self.voice_commands_enabled or not transcript:
            return False
        normalized = _normalize_command(transcript)
        return normalized in UNDO_COMMANDS and normalized not in self._commands

    def process(
        self,
        transcript: str | None,
        *,
        rms: float | None = None,
        silence_rms_threshold: float = 0.002,
        speech_detected: bool | None = None,
    ) -> str:
        cleaned = clean_transcript(
            transcript,
            rms=rms,
            silence_rms_threshold=silence_rms_threshold,
            speech_detected=speech_detected,
        )
        if not cleaned:
            return ""

        literal = _LITERAL_PREFIX.fullmatch(cleaned)
        if literal is not None and _canonical_casefold(literal.group(1)) == "literal":
            return literal.group(2).strip()

        if self.voice_commands_enabled:
            command = self._commands.get(_normalize_command(cleaned))
            if command is not None:
                return command

        if self.voice_commands_enabled and self.inline_commands:
            cleaned = _apply_inline_punctuation(cleaned)
        if self._replacement_trie is None:
            return cleaned
        return _apply_replacements(cleaned, self._replacement_trie)


def _apply_inline_punctuation(text: str) -> str:
    """Turn "hello comma world" into "hello, world".

    Opt-in because it cannot tell "the period of time" from a command. Only the
    seven punctuation words are touched, and ASR's own punctuation around them
    is absorbed so the mark is not doubled.
    """

    def replace(match: re.Match[str]) -> str:
        return INLINE_PUNCTUATION[match.group(1).lower()]

    result = _INLINE_PATTERN.sub(replace, text)
    # Restore the space that followed the removed word: "hello,world" -> "hello, world".
    return re.sub(r"([,;:.!?])(?=[A-Za-z0-9])", r"\1 ", result)


def _normalize_hallucination(text: str) -> str:
    normalized = re.sub(r"\s+", " ", text.casefold()).strip()
    return normalized.strip('"“”')


def _is_known_silence_hallucination(text: str) -> bool:
    return _normalize_hallucination(text) in KNOWN_SILENCE_HALLUCINATIONS


def _normalize_command(text: str) -> str:
    normalized = _canonical_casefold(_collapse_whitespace(text))
    return normalized.rstrip(_COMMAND_TRAILING_PUNCTUATION).rstrip()


def _normalize_replacement(text: str) -> str:
    return _canonical_casefold(_collapse_whitespace(text))


def _canonical_casefold(text: str) -> str:
    return unicodedata.normalize("NFD", text.casefold())


def _contains_letter_or_number(text: str) -> bool:
    return any(character.isalnum() for character in text)


def _collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


class _TrieNode:
    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.failure: _TrieNode | None = None
        self.terminal: _CompiledRule | None = None
        self.matches: tuple[_CompiledRule, ...] = ()
        self.open_end_matches: tuple[_CompiledRule, ...] = ()


class _CompiledRule:
    def __init__(self, phrase: str, normalized_length: int, output: str) -> None:
        self.output = output
        self.normalized_length = normalized_length
        self.starts_with_word = _is_word_character(phrase[0])
        self.ends_with_word = _is_word_character(phrase[-1])


def _build_replacement_trie(rules: Iterable[PhraseRule]) -> _TrieNode | None:
    rules = list(rules)
    if not rules:
        return None

    root = _TrieNode()
    for rule in rules:
        phrase = _collapse_whitespace(rule.spoken)
        normalized = _normalize_replacement(phrase)
        if not _contains_letter_or_number(normalized):
            continue
        node = root
        for character in normalized:
            node = node.children.setdefault(character, _TrieNode())
        node.terminal = _CompiledRule(phrase, len(normalized), rule.output)
    if not root.children:
        return None
    _populate_failure_links(root)
    return root


def _populate_failure_links(root: _TrieNode) -> None:
    root.failure = root
    queue: deque[_TrieNode] = deque()
    for child in root.children.values():
        child.failure = root
        child.matches = (child.terminal,) if child.terminal is not None else ()
        child.open_end_matches = tuple(rule for rule in child.matches if not rule.ends_with_word)
        queue.append(child)

    while queue:
        node = queue.popleft()
        for character, child in node.children.items():
            fallback = node.failure or root
            while fallback is not root and character not in fallback.children:
                fallback = fallback.failure or root
            failure = fallback.children.get(character, root)
            child.failure = failure
            own_match = (child.terminal,) if child.terminal is not None else ()
            child.matches = own_match + failure.matches
            child.open_end_matches = tuple(
                rule for rule in child.matches if not rule.ends_with_word
            )
            queue.append(child)


def _apply_replacements(text: str, root: _TrieNode) -> str:
    characters, starts, ends = _casefolded_text_units(text)
    if not characters:
        return text

    best_matches: dict[int, tuple[int, int, int, str]] = {}
    node = root
    for unit_end, character in enumerate(characters):
        while node is not root and character not in node.children:
            node = node.failure or root
        node = node.children.get(character, root)
        candidate_end = unit_end + 1
        original_end = ends[unit_end]
        followed_by_word = original_end < len(text) and _is_word_character(text[original_end])
        candidates = node.open_end_matches if followed_by_word else node.matches
        for rule in candidates:
            unit_start = candidate_end - rule.normalized_length
            # Never begin or finish in the middle of a casefold or canonical
            # decomposition expansion belonging to one original grapheme.
            if unit_start > 0 and starts[unit_start] == starts[unit_start - 1]:
                continue
            if (
                candidate_end < len(characters)
                and starts[candidate_end] == starts[candidate_end - 1]
            ):
                continue
            original_start = starts[unit_start]
            if not _has_valid_boundaries(text, original_start, original_end, rule):
                continue
            previous = best_matches.get(unit_start)
            if previous is None or candidate_end > previous[0]:
                best_matches[unit_start] = (
                    candidate_end,
                    original_start,
                    original_end,
                    rule.output,
                )

    output: list[str] = []
    original_cursor = 0
    unit_index = 0
    while unit_index < len(characters):
        best_match = best_matches.get(unit_index)
        if best_match is None:
            unit_index += 1
            continue
        unit_index, original_start, original_end, replacement = best_match
        output.append(text[original_cursor:original_start])
        output.append(replacement)
        original_cursor = original_end

    output.append(text[original_cursor:])
    return "".join(output)


def _casefolded_text_units(text: str) -> tuple[list[str], list[int], list[int]]:
    characters: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    index = 0
    while index < len(text):
        if text[index].isspace():
            whitespace_start = index
            while index < len(text) and text[index].isspace():
                index += 1
            characters.append(" ")
            starts.append(whitespace_start)
            ends.append(index)
            continue
        cluster_start = index
        index += 1
        while index < len(text) and unicodedata.category(text[index]).startswith("M"):
            index += 1
        folded = _canonical_casefold(text[cluster_start:index])
        for character in folded:
            characters.append(character)
            starts.append(cluster_start)
            ends.append(index)
    return characters, starts, ends


def _has_valid_boundaries(
    text: str,
    start: int,
    end: int,
    rule: _CompiledRule,
) -> bool:
    if rule.starts_with_word and start > 0 and _is_word_character(text[start - 1]):
        return False
    return not (rule.ends_with_word and end < len(text) and _is_word_character(text[end]))


def _is_word_character(character: str) -> bool:
    return (
        character.isalnum() or character == "_" or unicodedata.category(character).startswith("M")
    )
