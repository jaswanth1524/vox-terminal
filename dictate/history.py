from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

# Menu titles for recent transcripts are cut to this many characters.
PREVIEW_LENGTH = 48


@dataclass(frozen=True)
class HistoryEntry:
    text: str
    created_at: datetime


def preview(text: str, length: int = PREVIEW_LENGTH) -> str:
    """One-line summary of a transcript for a menu title."""

    single_line = " ".join(text.split())
    if not single_line:
        return "(whitespace)"
    if len(single_line) <= length:
        return single_line
    return single_line[: length - 1].rstrip() + "…"


class TranscriptHistory:
    def __init__(self, max_size: int = 20) -> None:
        self.max_size = max_size
        self._entries: deque[HistoryEntry] = deque(maxlen=max_size or 0)
        self._lock = threading.Lock()
        self._listener: Callable[[], None] | None = None

    def set_listener(self, listener: Callable[[], None] | None) -> None:
        """Call ``listener`` after every change; it runs on the changing thread."""

        self._listener = listener

    def resize(self, max_size: int) -> None:
        """Keep the newest entries that fit; zero turns history off and clears it."""

        with self._lock:
            self.max_size = max_size
            # Newest entries sit on the left; deque(maxlen) alone would keep the oldest.
            newest = list(self._entries)[: max(max_size, 0)]
            self._entries = deque(newest, maxlen=max_size or 0)
        self._notify()

    def latest(self) -> HistoryEntry | None:
        with self._lock:
            return self._entries[0] if self._entries else None

    def add(self, text: str, *, created_at: datetime | None = None) -> None:
        if not text or self.max_size == 0:
            return
        entry = HistoryEntry(
            text=text,
            created_at=created_at or datetime.now().astimezone(),
        )
        with self._lock:
            self._entries.appendleft(entry)
        self._notify()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
        self._notify()

    def _notify(self) -> None:
        listener = self._listener
        if listener is None:
            return
        try:
            listener()
        except Exception:
            # A menu refresh must never break dictation.
            logging.exception("History listener failed.")

    def entries(self) -> list[HistoryEntry]:
        with self._lock:
            return list(self._entries)

    def render(self) -> str:
        entries = self.entries()
        if not entries:
            return "No transcript history yet."
        lines: list[str] = []
        for index, entry in enumerate(entries, start=1):
            timestamp = entry.created_at.strftime("%H:%M:%S")
            rendered_text = (
                entry.text.replace("\\", "\\\\")
                .replace("\r", "\\r")
                .replace("\n", "\\n")
                .replace("\t", "\\t")
            )
            lines.append(f"{index}. [{timestamp}] {rendered_text}")
        return "\n".join(lines)
