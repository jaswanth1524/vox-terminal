from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from AppKit import (
    NSAlert,
    NSApp,
    NSBackingStoreBuffered,
    NSButton,
    NSMakeRect,
    NSMenu,
    NSMenuItem,
    NSPopUpButton,
    NSScrollView,
    NSSwitchButton,
    NSTextField,
    NSTextView,
    NSWindow,
    NSWindowStyleMaskClosable,
    NSWindowStyleMaskTitled,
)
from Foundation import NSObject

from .config import AppConfig, AppProfile, PhraseRule, validate_config
from .recorder import input_device_names

ENGINE_TITLES = {
    "parakeet": "Parakeet — Fast English",
    "whisper": "Whisper — Multilingual",
}
# Titles mirror dictate.hotkey.HOTKEYS; kept here so Settings never imports pynput.
HOTKEY_TITLES = {
    "right_option": "Right Option",
    "right_command": "Right Command",
    "right_control": "Right Control",
    "right_shift": "Right Shift",
    "f13": "F13",
    "f14": "F14",
    "f15": "F15",
}
MODE_TITLES = {
    "hold": "Hold to talk",
    "toggle": "Press to start/stop",
    "hybrid": "Tap to latch, hold to talk",
}
DEFAULT_INPUT_TITLE = "System default microphone"
_DISCONNECTED_SUFFIX = " (not connected)"


def input_device_title(name: str, available: list[str]) -> str:
    if not name:
        return DEFAULT_INPUT_TITLE
    return name if name in available else name + _DISCONNECTED_SUFFIX


def input_device_titles(current: str, available: list[str]) -> list[str]:
    """Popup titles; a saved device that is unplugged stays selectable."""

    titles = [DEFAULT_INPUT_TITLE, *available]
    if current and current not in available:
        titles.append(current + _DISCONNECTED_SUFFIX)
    return titles


def input_device_from_title(title: str) -> str:
    if title == DEFAULT_INPUT_TITLE:
        return ""
    return title.removesuffix(_DISCONNECTED_SUFFIX)


AUTO_LANGUAGE = "auto"


def _key_for_title(choices: dict[str, str], title: str, label: str) -> str:
    for key, choice_title in choices.items():
        if choice_title == title:
            return key
    raise ValueError(f"Unknown {label}: {title}")


LANGUAGE_CHOICES = (
    (AUTO_LANGUAGE, "Auto-detect"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("nl", "Dutch"),
    ("ru", "Russian"),
    ("hi", "Hindi"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("zh", "Chinese"),
    ("ar", "Arabic"),
)


def language_titles(current: str) -> list[str]:
    """Popup titles, keeping a hand-configured code selectable."""

    titles = [f"{name} ({code})" for code, name in LANGUAGE_CHOICES]
    if current not in {code for code, _name in LANGUAGE_CHOICES}:
        titles.append(f"Custom ({current})")
    return titles


def language_title(code: str) -> str:
    for choice_code, name in LANGUAGE_CHOICES:
        if choice_code == code:
            return f"{name} ({code})"
    return f"Custom ({code})"


def language_code(title: str) -> str:
    """Inverse of :func:`language_title`; the code is the parenthesized suffix."""

    if title.endswith(")") and "(" in title:
        return title[title.rindex("(") + 1 : -1]
    return title.strip()


def engine_uses_language(engine: str) -> bool:
    # Parakeet v2 is English-only and ignores language and vocabulary hints.
    return engine == "whisper"


# Characters str.splitlines() treats as line breaks besides \n; the editor must
# escape them or a rule would be split across lines on the next save.
_LINE_BREAKS = "\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"


def _decode_rule_output(value: str, field_name: str, line_number: int) -> str:
    decoded: list[str] = []
    index = 0
    escapes = {"n": "\n", "r": "\r", "s": " ", "t": "\t", "\\": "\\"}
    while index < len(value):
        character = value[index]
        if character != "\\":
            decoded.append(character)
            index += 1
            continue
        if index + 1 >= len(value):
            raise ValueError(f"{field_name}, line {line_number}: dangling escape in output")
        escaped = value[index + 1]
        if escaped == "u":
            digits = value[index + 2 : index + 6]
            if len(digits) != 4 or any(c not in "0123456789abcdefABCDEF" for c in digits):
                raise ValueError(f"{field_name}, line {line_number}: \\u needs four hex digits")
            decoded.append(chr(int(digits, 16)))
            index += 6
            continue
        if escaped not in escapes:
            raise ValueError(f"{field_name}, line {line_number}: unsupported escape \\{escaped}")
        decoded.append(escapes[escaped])
        index += 2
    return "".join(decoded)


def parse_phrase_rules(text: str, field_name: str) -> tuple[PhraseRule, ...]:
    """Parse editable ``spoken => output`` rules with line-specific errors."""

    rules: list[PhraseRule] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip(" \t"):
            continue
        spoken, delimiter, output = line.partition("=>")
        if not delimiter:
            raise ValueError(
                f"{field_name}, line {line_number}: missing delimiter; expected 'spoken => output'"
            )
        spoken = spoken.strip()
        # Whitespace around the editable syntax is presentation-only. Intentional
        # edge spaces are represented as ``\s`` so they survive round trips.
        output = output.strip(" \t")
        if not spoken:
            raise ValueError(f"{field_name}, line {line_number}: spoken phrase is empty")
        if not output:
            raise ValueError(f"{field_name}, line {line_number}: output is empty")
        rules.append(
            PhraseRule(
                spoken=spoken,
                output=_decode_rule_output(output, field_name, line_number),
            )
        )
    return tuple(rules)


def format_phrase_rules(rules: tuple[PhraseRule, ...]) -> str:
    """Format phrase rules for editing without losing control characters."""

    lines = []
    for rule in rules:
        leading_spaces = len(rule.output) - len(rule.output.lstrip(" "))
        remainder = rule.output[leading_spaces:]
        trailing_spaces = len(remainder) - len(remainder.rstrip(" "))
        core_end = len(rule.output) - trailing_spaces if trailing_spaces else None
        output = rule.output[leading_spaces:core_end]
        output = (
            output.replace("\\", "\\\\")
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
        )
        output = "".join(
            f"\\u{ord(character):04x}" if character in _LINE_BREAKS else character
            for character in output
        )
        output = (r"\s" * leading_spaces) + output + (r"\s" * trailing_spaces)
        lines.append(f"{rule.spoken} => {output}")
    return "\n".join(lines)


_SPACE_CHOICES = {"auto": None, "off": False, "always": True}
_INLINE_CHOICES = {"on": True, "off": False}


def parse_app_profiles(text: str, existing: tuple[AppProfile, ...] = ()) -> tuple[AppProfile, ...]:
    """Parse ``bundle.id: paste=keystroke, space=off, inline=on`` lines.

    Per-app replacement rules are edited in config.toml; they are carried over
    from ``existing`` for every app still listed.
    """

    rules = {profile.bundle_id: profile.replacement_rules for profile in existing}
    profiles: list[AppProfile] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        bundle_id, colon, options = line.partition(":")
        bundle_id = bundle_id.strip()
        where = f"App profiles, line {line_number}"
        if not colon or not bundle_id:
            raise ValueError(f"{where}: expected 'bundle.id: paste=..., space=..., inline=...'")
        values: dict[str, object] = {}
        for option in filter(None, (part.strip() for part in options.split(","))):
            key, equals, value = (piece.strip().lower() for piece in option.partition("="))
            if not equals:
                raise ValueError(f"{where}: {option!r} needs a value, like paste=keystroke")
            if key == "paste" and value in {"clipboard", "keystroke"}:
                values["paste_mode"] = value
            elif key == "space" and value in _SPACE_CHOICES:
                values["add_leading_space"] = _SPACE_CHOICES[value]
            elif key == "inline" and value in _INLINE_CHOICES:
                values["inline_voice_commands"] = _INLINE_CHOICES[value]
            else:
                raise ValueError(
                    f"{where}: unknown option {option!r} (use paste=clipboard|keystroke, "
                    "space=auto|off|always, inline=on|off)"
                )
        profiles.append(
            AppProfile(bundle_id, replacement_rules=rules.get(bundle_id, ()), **values)  # type: ignore[arg-type]
        )
    return tuple(profiles)


def format_app_profiles(profiles: tuple[AppProfile, ...]) -> str:
    lines = []
    for profile in profiles:
        options = []
        if profile.paste_mode is not None:
            options.append(f"paste={profile.paste_mode}")
        if profile.add_leading_space is not None:
            options.append(f"space={'always' if profile.add_leading_space else 'off'}")
        if profile.inline_voice_commands is not None:
            options.append(f"inline={'on' if profile.inline_voice_commands else 'off'}")
        lines.append(f"{profile.bundle_id}: {', '.join(options)}".rstrip())
    return "\n".join(lines)


@dataclass(frozen=True)
class SettingsForm:
    """Raw values read from the Settings window controls."""

    engine_title: str
    mode_title: str
    hotkey_title: str
    language: str
    paste_mode_title: str
    input_device: str
    sounds: bool
    keep_microphone_open: bool
    live_preview: bool
    restore_clipboard: bool
    voice_commands_enabled: bool
    inline_voice_commands: bool
    vocabulary: str
    replacements: str
    voice_macros: str
    # Advanced numeric fields as typed; None keeps the current value.
    vad_silence_seconds: str | None = None
    vad_min_speech_seconds: str | None = None
    max_recording_seconds: str | None = None
    clipboard_restore_delay_ms: str | None = None
    # One app per line; None keeps the current profiles.
    app_profiles: str | None = None


def _number(text: str | None, current: float, label: str, *, integer: bool = False) -> float:
    if text is None:
        return current
    cleaned = text.strip()
    try:
        return int(cleaned) if integer else float(cleaned)
    except ValueError:
        kind = "a whole number" if integer else "a number"
        raise ValueError(f"{label} must be {kind}, not {cleaned!r}") from None


def save_button_title(config: AppConfig, engine: str) -> str:
    """Only an engine switch reloads the model; everything else applies in place."""

    return "Save & Restart" if engine != config.engine else "Save"


def config_from_form(config: AppConfig, form: SettingsForm) -> AppConfig:
    """Map Settings controls onto ``config``; raises ValueError for invalid input."""

    engine = next(
        (key for key, title in ENGINE_TITLES.items() if title == form.engine_title),
        None,
    )
    if engine is None:
        raise ValueError(f"Unknown speech engine: {form.engine_title}")
    vocabulary = tuple(term.strip() for term in form.vocabulary.splitlines() if term.strip())
    updated = replace(
        config,
        engine=engine,
        mode=_key_for_title(MODE_TITLES, form.mode_title, "recording mode"),
        hotkey=_key_for_title(HOTKEY_TITLES, form.hotkey_title, "hotkey"),
        language=form.language.strip() or "en",
        paste_mode=form.paste_mode_title.lower(),
        input_device=form.input_device,
        sounds=form.sounds,
        keep_microphone_open=form.keep_microphone_open,
        live_preview=form.live_preview,
        restore_clipboard=form.restore_clipboard,
        custom_vocabulary=vocabulary,
        voice_commands_enabled=form.voice_commands_enabled,
        inline_voice_commands=form.inline_voice_commands,
        replacement_rules=parse_phrase_rules(form.replacements, "Replacements"),
        voice_macros=parse_phrase_rules(form.voice_macros, "Voice macros"),
        vad_silence_seconds=_number(
            form.vad_silence_seconds, config.vad_silence_seconds, "Auto-stop silence"
        ),
        vad_min_speech_seconds=_number(
            form.vad_min_speech_seconds, config.vad_min_speech_seconds, "Minimum speech"
        ),
        max_recording_seconds=int(
            _number(
                form.max_recording_seconds,
                config.max_recording_seconds,
                "Maximum recording",
                integer=True,
            )
        ),
        clipboard_restore_delay_ms=int(
            _number(
                form.clipboard_restore_delay_ms,
                config.clipboard_restore_delay_ms,
                "Clipboard restore delay",
                integer=True,
            )
        ),
    )
    if form.app_profiles is not None:
        updated = replace(
            updated, app_profiles=parse_app_profiles(form.app_profiles, config.app_profiles)
        )
    validate_config(updated)
    return updated


def _label(text: str, x: float, y: float, width: float = 150) -> NSTextField:
    label = NSTextField.labelWithString_(text)
    label.setFrame_(NSMakeRect(x, y, width, 24))
    return label


class _SettingsActions(NSObject):
    def initWithDialog_(self, dialog: SettingsDialog) -> _SettingsActions | None:
        self = self.init()
        if self is not None:
            self.dialog = dialog
        return self

    def save_(self, _sender: object) -> None:
        try:
            self.dialog.updated_config = self.dialog._read_config()
        except Exception as exc:  # noqa: BLE001 - show any validation error
            alert = NSAlert.alloc().init()
            alert.setMessageText_("Could not save settings")
            alert.setInformativeText_(str(exc))
            alert.addButtonWithTitle_("OK")
            alert.runModal()
            return
        self.dialog.accepted = True
        NSApp.stopModalWithCode_(1)

    def cancel_(self, _sender: object) -> None:
        NSApp.stopModalWithCode_(0)

    def engineChanged_(self, _sender: object) -> None:
        self.dialog._sync_engine_controls()

    def windowWillClose_(self, _notification: object) -> None:
        # The title-bar close button must end the modal session like Cancel,
        # otherwise the app stays trapped in an invisible modal loop.
        if NSApp.modalWindow() is not None:
            NSApp.stopModalWithCode_(0)


EDIT_MENU_ITEMS = (
    ("Undo", "undo:", "z"),
    ("Redo", "redo:", "Z"),
    (None, None, None),
    ("Cut", "cut:", "x"),
    ("Copy", "copy:", "c"),
    ("Paste", "paste:", "v"),
    ("Select All", "selectAll:", "a"),
)


def ensure_edit_menu(app: Any = None) -> None:
    """Give the menu-bar app key equivalents so Cmd-C/V/X/A/Z work in text fields.

    Accessory apps have no main menu, and AppKit routes these shortcuts through it.
    """

    app = app or NSApp
    main_menu = app.mainMenu()
    if main_menu is not None and main_menu.itemWithTitle_("Edit") is not None:
        return
    if main_menu is None:
        main_menu = NSMenu.alloc().initWithTitle_("Main")
        # The first item is always treated as the application menu.
        main_menu.addItem_(NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("", None, ""))
        app.setMainMenu_(main_menu)
    edit_menu = NSMenu.alloc().initWithTitle_("Edit")
    for title, action, key in EDIT_MENU_ITEMS:
        if title is None:
            edit_menu.addItem_(NSMenuItem.separatorItem())
        else:
            edit_menu.addItemWithTitle_action_keyEquivalent_(title, action, key)
    edit_item = NSMenuItem.alloc().initWithTitle_action_keyEquivalent_("Edit", None, "")
    edit_item.setSubmenu_(edit_menu)
    main_menu.addItem_(edit_item)


class SettingsDialog:
    """Small native preferences window for frequently changed settings."""

    def __init__(self, config: AppConfig, last_app: str | None = None) -> None:
        self.config = config
        self.accepted = False
        self.updated_config: AppConfig | None = None
        self.window = NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 640, 820),
            NSWindowStyleMaskTitled | NSWindowStyleMaskClosable,
            NSBackingStoreBuffered,
            False,
        )
        self.window.setTitle_("Vox Terminal Settings")
        self.window.center()
        content = self.window.contentView()

        content.addSubview_(_label("Speech engine", 24, 776))
        self.engine = NSPopUpButton.alloc().initWithFrame_pullsDown_(
            NSMakeRect(180, 776, 420, 26), False
        )
        self.engine.addItemsWithTitles_(list(ENGINE_TITLES.values()))
        self.engine.selectItemWithTitle_(ENGINE_TITLES[config.engine])
        content.addSubview_(self.engine)

        content.addSubview_(_label("Hotkey and mode", 24, 740))
        self.hotkey = NSPopUpButton.alloc().initWithFrame_pullsDown_(
            NSMakeRect(180, 740, 205, 26), False
        )
        self.hotkey.addItemsWithTitles_(list(HOTKEY_TITLES.values()))
        self.hotkey.selectItemWithTitle_(HOTKEY_TITLES.get(config.hotkey, config.hotkey))
        content.addSubview_(self.hotkey)
        self.mode = NSPopUpButton.alloc().initWithFrame_pullsDown_(
            NSMakeRect(395, 740, 205, 26), False
        )
        self.mode.addItemsWithTitles_(list(MODE_TITLES.values()))
        self.mode.selectItemWithTitle_(MODE_TITLES.get(config.mode, config.mode))
        content.addSubview_(self.mode)

        content.addSubview_(_label("Language", 24, 704))
        self.language = NSPopUpButton.alloc().initWithFrame_pullsDown_(
            NSMakeRect(180, 704, 420, 26), False
        )
        self.language.addItemsWithTitles_(language_titles(config.language))
        self.language.selectItemWithTitle_(language_title(config.language))
        content.addSubview_(self.language)

        content.addSubview_(_label("Paste and microphone", 24, 668))
        self.paste_mode = NSPopUpButton.alloc().initWithFrame_pullsDown_(
            NSMakeRect(180, 668, 205, 26), False
        )
        self.paste_mode.addItemsWithTitles_(["Clipboard", "Keystroke"])
        self.paste_mode.selectItemWithTitle_(config.paste_mode.title())
        content.addSubview_(self.paste_mode)
        self.input_device = NSPopUpButton.alloc().initWithFrame_pullsDown_(
            NSMakeRect(395, 668, 205, 26), False
        )
        available_inputs = input_device_names()
        self.input_device.addItemsWithTitles_(
            input_device_titles(config.input_device, available_inputs)
        )
        self.input_device.selectItemWithTitle_(
            input_device_title(config.input_device, available_inputs)
        )
        content.addSubview_(self.input_device)

        self.sounds = self._checkbox(
            "Play start and stop sounds", 180, 632, config.sounds, width=205
        )
        self.keep_microphone_open = self._checkbox(
            "Keep microphone open", 395, 632, config.keep_microphone_open, width=205
        )
        self.keep_microphone_open.setToolTip_(
            "Captures the first syllable instantly. macOS shows its microphone "
            "indicator the whole time Vox Terminal is running."
        )
        content.addSubview_(self.keep_microphone_open)
        self.restore = self._checkbox(
            "Restore clipboard", 180, 600, config.restore_clipboard, width=205
        )
        self.restore.setToolTip_(
            "After pasting, puts back whatever you had copied (text, images, files)."
        )
        self.live_preview = self._checkbox(
            "Live preview (Parakeet)", 395, 600, config.live_preview, width=205
        )
        self.live_preview.setToolTip_(
            "Shows an approximate transcript in a floating panel while you speak. "
            "Uses extra GPU time during recording; the pasted text is unaffected."
        )
        content.addSubview_(self.live_preview)
        content.addSubview_(self.sounds)
        content.addSubview_(self.restore)

        self.voice_commands_enabled = self._checkbox(
            "Voice commands", 180, 568, config.voice_commands_enabled, width=205
        )
        content.addSubview_(self.voice_commands_enabled)
        self.inline_voice_commands = self._checkbox(
            "Inline commands", 395, 568, config.inline_voice_commands, width=205
        )
        self.inline_voice_commands.setToolTip_(
            'Voice commands inside a sentence: "comma", "period", "new line", '
            '"open paren", "hyphen", "all caps" ... "The period of time" would be '
            "changed too, so it is off by default."
        )
        content.addSubview_(self.inline_voice_commands)

        content.addSubview_(_label("Vocabulary", 24, 534))
        hint = _label("One term per line (Whisper only)", 180, 534, width=420)
        hint.setTextColor_(hint.textColor().colorWithAlphaComponent_(0.65))
        content.addSubview_(hint)
        scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(180, 472, 420, 56))
        scroll.setHasVerticalScroller_(True)
        self.vocabulary = NSTextView.alloc().initWithFrame_(NSMakeRect(0, 0, 406, 56))
        self.vocabulary.setString_("\n".join(config.custom_vocabulary))
        scroll.setDocumentView_(self.vocabulary)
        content.addSubview_(scroll)

        content.addSubview_(_label("Replacements", 24, 442))
        replacement_hint = _label(
            r"One per line: spoken => output (escapes: \n, \s, \t, \uXXXX, \\)",
            180,
            442,
            width=420,
        )
        replacement_hint.setTextColor_(replacement_hint.textColor().colorWithAlphaComponent_(0.65))
        content.addSubview_(replacement_hint)
        replacement_scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(180, 354, 420, 80))
        replacement_scroll.setHasVerticalScroller_(True)
        self.replacements = NSTextView.alloc().initWithFrame_(NSMakeRect(0, 0, 406, 80))
        self.replacements.setString_(format_phrase_rules(config.replacement_rules))
        replacement_scroll.setDocumentView_(self.replacements)
        content.addSubview_(replacement_scroll)

        content.addSubview_(_label("Voice macros", 24, 324))
        macro_hint = _label(
            r"One per line: spoken => output (custom macros override built-ins)",
            180,
            324,
            width=420,
        )
        macro_hint.setTextColor_(macro_hint.textColor().colorWithAlphaComponent_(0.65))
        content.addSubview_(macro_hint)
        macro_scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(180, 230, 420, 86))
        macro_scroll.setHasVerticalScroller_(True)
        self.voice_macros = NSTextView.alloc().initWithFrame_(NSMakeRect(0, 0, 406, 86))
        self.voice_macros.setString_(format_phrase_rules(config.voice_macros))
        macro_scroll.setDocumentView_(self.voice_macros)
        content.addSubview_(macro_scroll)

        content.addSubview_(_label("Auto-stop", 24, 194))
        self.vad_silence_seconds = self._number_field(
            "Silence (s)", 180, 194, config.vad_silence_seconds
        )
        self.vad_min_speech_seconds = self._number_field(
            "Min speech (s)", 395, 194, config.vad_min_speech_seconds
        )
        content.addSubview_(_label("Limits", 24, 158))
        self.max_recording_seconds = self._number_field(
            "Max recording (s)", 180, 158, config.max_recording_seconds
        )
        self.clipboard_restore_delay_ms = self._number_field(
            "Restore delay (ms)", 395, 158, config.clipboard_restore_delay_ms
        )

        content.addSubview_(_label("App profiles", 24, 116))
        profile_help = (
            "One app per line: bundle.id: paste=clipboard|keystroke, "
            "space=auto|off|always, inline=on|off. Per-app replacement rules "
            "live in config.toml and are kept when you save."
        )
        profile_hint = _label(
            f"Last app: {last_app}" if last_app else "bundle.id: paste=keystroke, space=off",
            180,
            116,
            width=420,
        )
        profile_hint.setTextColor_(profile_hint.textColor().colorWithAlphaComponent_(0.65))
        profile_hint.setSelectable_(True)  # so the bundle id can be copied
        profile_hint.setToolTip_(profile_help)
        content.addSubview_(profile_hint)
        profile_scroll = NSScrollView.alloc().initWithFrame_(NSMakeRect(180, 62, 420, 50))
        profile_scroll.setHasVerticalScroller_(True)
        self.app_profiles = NSTextView.alloc().initWithFrame_(NSMakeRect(0, 0, 406, 50))
        self.app_profiles.setString_(format_app_profiles(config.app_profiles))
        self.app_profiles.setToolTip_(profile_help)
        profile_scroll.setDocumentView_(self.app_profiles)
        content.addSubview_(profile_scroll)

        self.actions = _SettingsActions.alloc().initWithDialog_(self)
        self.window.setDelegate_(self.actions)
        self.engine.setTarget_(self.actions)
        self.engine.setAction_("engineChanged:")
        cancel = self._button("Cancel", 432, 22, "cancel:")
        cancel.setKeyEquivalent_("\x1b")
        self.save = self._button(
            save_button_title(config, config.engine), 512, 22, "save:", width=88
        )
        self.save.setKeyEquivalent_("\r")
        content.addSubview_(cancel)
        content.addSubview_(self.save)
        self._sync_engine_controls()

    def _checkbox(
        self, title: str, x: float, y: float, enabled: bool, *, width: float = 420
    ) -> NSButton:
        button = NSButton.alloc().initWithFrame_(NSMakeRect(x, y, width, 24))
        button.setButtonType_(NSSwitchButton)
        button.setTitle_(title)
        button.setState_(1 if enabled else 0)
        return button

    def _number_field(self, title: str, x: float, y: float, value: float) -> NSTextField:
        content = self.window.contentView()
        content.addSubview_(_label(title, x, y, width=135))
        field = NSTextField.alloc().initWithFrame_(NSMakeRect(x + 140, y, 65, 24))
        field.setStringValue_(f"{value:g}")
        content.addSubview_(field)
        return field

    def _button(
        self,
        title: str,
        x: float,
        y: float,
        action: str,
        *,
        width: float = 70,
    ) -> NSButton:
        button = NSButton.alloc().initWithFrame_(NSMakeRect(x, y, width, 30))
        button.setTitle_(title)
        button.setBezelStyle_(1)
        button.setTarget_(self.actions)
        button.setAction_(action)
        return button

    def _sync_engine_controls(self) -> None:
        engine = next(
            (
                key
                for key, title in ENGINE_TITLES.items()
                if title == str(self.engine.titleOfSelectedItem())
            ),
            self.config.engine,
        )
        enabled = engine_uses_language(engine)
        self.language.setEnabled_(enabled)
        self.vocabulary.setEditable_(enabled)
        self.vocabulary.setSelectable_(True)
        # The streaming preview exists only for Parakeet.
        self.live_preview.setEnabled_(engine == "parakeet")
        self.save.setTitle_(save_button_title(self.config, engine))

    def run(self) -> AppConfig | None:
        ensure_edit_menu()
        # A menu-bar app is never frontmost on its own; without this the window
        # can open behind the app the user was working in.
        NSApp.activateIgnoringOtherApps_(True)
        self.window.makeKeyAndOrderFront_(None)
        NSApp.runModalForWindow_(self.window)
        self.window.orderOut_(None)
        if not self.accepted:
            return None
        return self.updated_config

    def _read_config(self) -> AppConfig:
        return config_from_form(
            self.config,
            SettingsForm(
                engine_title=str(self.engine.titleOfSelectedItem()),
                mode_title=str(self.mode.titleOfSelectedItem()),
                hotkey_title=str(self.hotkey.titleOfSelectedItem()),
                language=language_code(str(self.language.titleOfSelectedItem())),
                paste_mode_title=str(self.paste_mode.titleOfSelectedItem()),
                input_device=input_device_from_title(str(self.input_device.titleOfSelectedItem())),
                sounds=bool(self.sounds.state()),
                keep_microphone_open=bool(self.keep_microphone_open.state()),
                live_preview=bool(self.live_preview.state()),
                restore_clipboard=bool(self.restore.state()),
                voice_commands_enabled=bool(self.voice_commands_enabled.state()),
                inline_voice_commands=bool(self.inline_voice_commands.state()),
                vocabulary=str(self.vocabulary.string()),
                replacements=str(self.replacements.string()),
                voice_macros=str(self.voice_macros.string()),
                vad_silence_seconds=str(self.vad_silence_seconds.stringValue()),
                vad_min_speech_seconds=str(self.vad_min_speech_seconds.stringValue()),
                max_recording_seconds=str(self.max_recording_seconds.stringValue()),
                clipboard_restore_delay_ms=str(self.clipboard_restore_delay_ms.stringValue()),
                app_profiles=str(self.app_profiles.string()),
            ),
        )
