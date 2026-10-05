from __future__ import annotations

from typing import Any

# Show the end of long transcripts; the start has usually scrolled past already.
PREVIEW_CHARACTERS = 110
LEVEL_BARS = "▁▂▃▄▅▆▇█"
# RMS that fills the meter; normal speech close to a laptop mic peaks near this.
LEVEL_FULL_SCALE = 0.12


def preview_tail(text: str, limit: int = PREVIEW_CHARACTERS) -> str:
    flat = " ".join(text.split())
    if len(flat) <= limit:
        return flat
    return "…" + flat[-(limit - 1) :].lstrip()


def level_bar(rms: float) -> str:
    """One block character whose height tracks microphone loudness."""

    fraction = min(1.0, max(0.0, rms / LEVEL_FULL_SCALE)) ** 0.5  # perceptual-ish
    return LEVEL_BARS[min(len(LEVEL_BARS) - 1, int(fraction * len(LEVEL_BARS)))]


class PreviewHud:
    """Floating, click-through panel that shows the live preview.

    It never becomes key or main, so the app being dictated into keeps focus.
    Must be created and updated on the main thread.
    """

    WIDTH = 620
    HEIGHT = 56
    BOTTOM_MARGIN = 96

    def __init__(self) -> None:
        from AppKit import (
            NSBackingStoreBuffered,
            NSColor,
            NSFont,
            NSMakeRect,
            NSPanel,
            NSStatusWindowLevel,
            NSTextField,
            NSWindowCollectionBehaviorCanJoinAllSpaces,
            NSWindowCollectionBehaviorFullScreenAuxiliary,
            NSWindowStyleMaskBorderless,
            NSWindowStyleMaskNonactivatingPanel,
        )

        self._panel: Any = NSPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, self.WIDTH, self.HEIGHT),
            NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel,
            NSBackingStoreBuffered,
            False,
        )
        self._panel.setLevel_(NSStatusWindowLevel)
        self._panel.setOpaque_(False)
        self._panel.setBackgroundColor_(NSColor.colorWithCalibratedWhite_alpha_(0.08, 0.86))
        self._panel.setIgnoresMouseEvents_(True)
        self._panel.setHasShadow_(True)
        self._panel.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        content = self._panel.contentView()
        content.setWantsLayer_(True)
        content.layer().setCornerRadius_(12.0)
        content.layer().setMasksToBounds_(True)
        self._label: Any = NSTextField.labelWithString_("")
        self._label.setFrame_(NSMakeRect(16, 14, self.WIDTH - 32, 28))
        self._label.setTextColor_(NSColor.whiteColor())
        self._label.setFont_(NSFont.systemFontOfSize_(17))
        self._label.setLineBreakMode_(4)  # NSLineBreakByTruncatingHead
        content.addSubview_(self._label)

    def show(self, text: str) -> None:
        self._label.setStringValue_(preview_tail(text))
        if not self._panel.isVisible():
            self._position()
            self._panel.orderFrontRegardless()

    def hide(self) -> None:
        self._panel.orderOut_(None)

    @property
    def visible(self) -> bool:
        return bool(self._panel.isVisible())

    def _position(self) -> None:
        from AppKit import NSScreen

        screen = NSScreen.mainScreen()
        if screen is None:
            return
        frame = screen.visibleFrame()
        x = frame.origin.x + (frame.size.width - self.WIDTH) / 2
        y = frame.origin.y + self.BOTTOM_MARGIN
        self._panel.setFrameOrigin_((x, y))
