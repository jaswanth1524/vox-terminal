from __future__ import annotations

import json
import logging
import re
import shutil
import time
import tomllib
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from .fileio import atomic_write_text
from .paths import DEFAULT_PATHS

CONFIG_PATH = DEFAULT_PATHS.config
DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"
DEFAULT_PARAKEET_MODEL = "mlx-community/parakeet-tdt-0.6b-v2"
DEFAULT_PARAKEET_BEAM_SIZE = 2
DEFAULT_SILENCE_RMS_THRESHOLD = 0.002

# Keys a rule output may press after its text, written as {return}, {enter}
# (an alias of return), or {tab}. Only at the end: pressing a key between two
# pastes would race apps that read the clipboard late.
_KEY_TOKEN = re.compile(r"\{(return|enter|tab)\}", re.IGNORECASE)
_TRAILING_KEYS = re.compile(r"(?:\{(?:return|enter|tab)\})+\s*\Z", re.IGNORECASE)


def split_key_actions(output: str) -> tuple[str, tuple[str, ...]]:
    """Split trailing key tokens off ``output``: "Hi{return}" -> ("Hi", ("return",))."""

    match = _TRAILING_KEYS.search(output)
    if match is None:
        return output, ()
    keys = tuple(
        "return" if key.casefold() == "enter" else key.casefold()
        for key in _KEY_TOKEN.findall(match.group())
    )
    return output[: match.start()], keys


# Mirrors dictate.hotkey.HOTKEYS without importing pynput into config loading.
SUPPORTED_HOTKEYS = (
    "right_option",
    "right_command",
    "right_control",
    "right_shift",
    "f13",
    "f14",
    "f15",
)
# Bump when a key is renamed or reinterpreted, and register a step in _MIGRATIONS.
CONFIG_VERSION = 1
MAX_PHRASE_RULES = 100
# Bound matcher construction and per-transcript work using the canonical rule key.
MAX_NORMALIZED_SPOKEN_PHRASE_LENGTH = 128


@dataclass(frozen=True)
class PhraseRule:
    spoken: str
    output: str


MAX_APP_PROFILES = 50
APP_PROFILE_KEYS = ("paste_mode", "add_leading_space", "inline_voice_commands", "replacement_rules")


@dataclass(frozen=True)
class AppProfile:
    """Overrides for one app, matched by its bundle identifier.

    None keeps the global setting. ``add_leading_space`` None keeps the automatic
    spacing between consecutive dictations; False never adds a space, True
    always does. Replacement rules are merged over the global ones.
    """

    bundle_id: str
    paste_mode: str | None = None
    add_leading_space: bool | None = None
    inline_voice_commands: bool | None = None
    replacement_rules: tuple[PhraseRule, ...] = ()


@dataclass(frozen=True)
class AppConfig:
    engine: str = "parakeet"
    hotkey: str = "right_option"
    mode: str = "hold"
    model: str = DEFAULT_MODEL
    parakeet_model: str = DEFAULT_PARAKEET_MODEL
    parakeet_beam_size: int = DEFAULT_PARAKEET_BEAM_SIZE
    parakeet_quantization_bits: int = 3
    language: str = "en"
    sounds: bool = True
    paste_mode: str = "clipboard"
    # Input device name from macOS Sound settings; empty uses the system default.
    input_device: str = ""
    # Opt-in: keep the input stream open for a 0.3 s pre-roll so the first
    # syllable is never clipped. macOS shows the microphone indicator meanwhile.
    keep_microphone_open: bool = False
    # Parakeet only: show an approximate transcript while recording.
    live_preview: bool = False
    restore_clipboard: bool = True
    # Wait before restoring the clipboard; apps known to read it late get 1 s.
    clipboard_restore_delay_ms: int = 300
    min_recording_ms: int = 300
    max_recording_seconds: int = 120
    silence_rms_threshold: float = DEFAULT_SILENCE_RMS_THRESHOLD
    initial_prompt: str | None = None
    custom_vocabulary: tuple[str, ...] = ()
    voice_commands_enabled: bool = True
    # Opt-in: also treat "comma", "period", ... spoken mid-sentence as punctuation.
    inline_voice_commands: bool = False
    replacement_rules: tuple[PhraseRule, ...] = ()
    voice_macros: tuple[PhraseRule, ...] = ()
    history_size: int = 20
    vad_auto_stop: bool = True
    vad_silence_seconds: float = 1.0
    vad_min_speech_seconds: float = 0.25
    vad_poll_seconds: float = 0.25
    app_profiles: tuple[AppProfile, ...] = ()

    def profile_for(self, bundle_id: str | None) -> AppProfile | None:
        if not bundle_id:
            return None
        return next((p for p in self.app_profiles if p.bundle_id == bundle_id), None)

    @property
    def whisper_initial_prompt(self) -> str | None:
        parts: list[str] = []
        if self.initial_prompt:
            parts.append(self.initial_prompt.strip())
        if self.custom_vocabulary:
            terms = ", ".join(self.custom_vocabulary)
            parts.append(f"Vocabulary hints: {terms}.")
        prompt = " ".join(part for part in parts if part)
        return prompt or None

    @property
    def selected_model(self) -> str:
        return self.parakeet_model if self.engine == "parakeet" else self.model


def _phrase_rules_from_toml(value: Any, key: str, path: Path) -> Any:
    if not isinstance(value, list):
        return value

    rules: list[PhraseRule] = []
    expected_keys = {"spoken", "output"}
    for index, item in enumerate(value, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"{path}: {key} item {index} must be an inline table")
        actual_keys = set(item)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            unknown = sorted(actual_keys - expected_keys)
            details: list[str] = []
            if missing:
                details.append(f"missing {', '.join(missing)}")
            if unknown:
                details.append(f"unknown {', '.join(unknown)}")
            raise ValueError(f"{path}: {key} item {index} has {', '.join(details)}")
        spoken = item["spoken"]
        rules.append(
            PhraseRule(
                spoken=spoken.strip() if isinstance(spoken, str) else spoken,
                output=item["output"],
            )
        )
    return tuple(rules)


def _app_profiles_from_toml(value: Any, path: Path) -> Any:
    if not isinstance(value, dict):
        raise ValueError(f'{path}: app_profiles must be a table of [app_profiles."<bundle id>"]')
    profiles: list[AppProfile] = []
    for bundle_id, table in value.items():
        if not isinstance(table, dict):
            raise ValueError(f"{path}: app_profiles.{bundle_id} must be a table")
        unknown = sorted(set(table) - set(APP_PROFILE_KEYS))
        if unknown:
            raise ValueError(
                f"{path}: app_profiles.{bundle_id} has unknown key(s): {', '.join(unknown)}"
            )
        rules = table.get("replacement_rules", ())
        if rules != ():
            rules = _phrase_rules_from_toml(
                rules, f"app_profiles.{bundle_id}.replacement_rules", path
            )
        profiles.append(
            AppProfile(
                bundle_id=bundle_id,
                paste_mode=table.get("paste_mode"),
                add_leading_space=table.get("add_leading_space"),
                inline_voice_commands=table.get("inline_voice_commands"),
                replacement_rules=rules,
            )
        )
    return tuple(profiles)


def _validate_app_profiles(profiles: Any, path: Path) -> None:
    if not isinstance(profiles, tuple):
        raise ValueError(f"{path}: app_profiles must be a table")
    if len(profiles) > MAX_APP_PROFILES:
        raise ValueError(f"{path}: app_profiles may contain at most {MAX_APP_PROFILES} apps")
    seen: set[str] = set()
    for profile in profiles:
        if not isinstance(profile, AppProfile):
            raise ValueError(f"{path}: app_profiles entries must be AppProfile")
        bundle_id = profile.bundle_id
        if (
            not isinstance(bundle_id, str)
            or not bundle_id
            or any(c.isspace() for c in bundle_id)
            or len(bundle_id) > 255
        ):
            raise ValueError(f"{path}: app profile bundle id {bundle_id!r} is not valid")
        if bundle_id in seen:
            raise ValueError(f"{path}: app_profiles lists {bundle_id} more than once")
        seen.add(bundle_id)
        where = f"app_profiles.{bundle_id}"
        if profile.paste_mode not in {None, "clipboard", "keystroke"}:
            raise ValueError(f"{path}: {where}.paste_mode must be 'clipboard' or 'keystroke'")
        for name in ("add_leading_space", "inline_voice_commands"):
            value = getattr(profile, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{path}: {where}.{name} must be true or false")
        _validate_phrase_rules(profile.replacement_rules, f"{where}.replacement_rules", path)


def _normalized_spoken(spoken: str, *, ignore_trailing_punctuation: bool) -> str:
    normalized = unicodedata.normalize("NFD", " ".join(spoken.split()).casefold())
    if ignore_trailing_punctuation:
        normalized = normalized.rstrip(".?!,").rstrip()
    return normalized


def _validate_phrase_rules(
    rules: Any,
    key: str,
    path: Path,
    *,
    ignore_trailing_punctuation: bool = False,
) -> None:
    if not isinstance(rules, tuple):
        raise ValueError(f"{path}: {key} must be a list of inline tables")
    if len(rules) > MAX_PHRASE_RULES:
        raise ValueError(f"{path}: {key} must contain at most {MAX_PHRASE_RULES} rules")

    normalized_phrases: set[str] = set()
    for index, rule in enumerate(rules, start=1):
        if not isinstance(rule, PhraseRule):
            raise ValueError(f"{path}: {key} item {index} must be a PhraseRule")
        if not isinstance(rule.spoken, str) or not rule.spoken.strip():
            raise ValueError(f"{path}: {key} item {index} spoken must be a non-empty string")
        if "=>" in rule.spoken or "\n" in rule.spoken or "\r" in rule.spoken:
            raise ValueError(f"{path}: {key} item {index} spoken cannot contain '=>' or a newline")
        if not isinstance(rule.output, str) or not rule.output:
            raise ValueError(f"{path}: {key} item {index} output must be a non-empty string")
        if _KEY_TOKEN.search(split_key_actions(rule.output)[0]):
            raise ValueError(
                f"{path}: {key} item {index} output may use {{return}}, {{enter}}, or "
                "{tab} only at the end"
            )

        normalized = _normalized_spoken(
            rule.spoken,
            ignore_trailing_punctuation=ignore_trailing_punctuation,
        )
        if not any(character.isalnum() for character in normalized):
            raise ValueError(f"{path}: {key} item {index} spoken must contain a letter or number")
        if len(normalized) > MAX_NORMALIZED_SPOKEN_PHRASE_LENGTH:
            raise ValueError(
                f"{path}: {key} item {index} spoken must be at most "
                f"{MAX_NORMALIZED_SPOKEN_PHRASE_LENGTH} normalized characters"
            )
        if normalized in normalized_phrases:
            raise ValueError(f"{path}: {key} contains duplicate spoken phrase {rule.spoken!r}")
        normalized_phrases.add(normalized)


# Settings that change which model is loaded or how it decodes. Anything else is
# applied to the running service without reloading the model.
ENGINE_FIELDS = frozenset(
    {
        "engine",
        "model",
        "parakeet_model",
        "parakeet_beam_size",
        "parakeet_quantization_bits",
    }
)
# Not engine fields: the hotkey listener is swapped in place, and Whisper reads
# its language and prompt (initial_prompt + custom_vocabulary) on every call.


def requires_engine_reload(old: AppConfig, new: AppConfig) -> bool:
    return any(getattr(old, name) != getattr(new, name) for name in ENGINE_FIELDS)


def load_config(path: Path = CONFIG_PATH, *, strict: bool = True) -> AppConfig:
    """Load configuration; ``strict=False`` ignores keys from other app versions."""

    if not path.exists():
        return AppConfig()

    with path.open("rb") as config_file:
        raw = tomllib.load(config_file)

    raw = _migrate(raw, path)
    unknown = _unknown_keys(raw)
    if unknown:
        joined = ", ".join(unknown)
        if strict:
            raise ValueError(f"Unknown config key(s) in {path}: {joined}")
        logging.warning("Ignoring unknown config key(s) in %s: %s", path, joined)
        for key in unknown:
            del raw[key]

    if "custom_vocabulary" in raw and isinstance(raw["custom_vocabulary"], list):
        raw["custom_vocabulary"] = tuple(
            term.strip() if isinstance(term, str) else term for term in raw["custom_vocabulary"]
        )
    for key in ("replacement_rules", "voice_macros"):
        if key in raw:
            raw[key] = _phrase_rules_from_toml(raw[key], key, path)
    if "app_profiles" in raw:
        raw["app_profiles"] = _app_profiles_from_toml(raw["app_profiles"], path)

    config = AppConfig(**raw)
    validate_config(config, path)
    return config


# Each step upgrades a raw table from version N to N + 1.
_MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}


def _migrate(raw: dict[str, Any], path: Path) -> dict[str, Any]:
    version = raw.pop("config_version", 1)
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"{path}: config_version must be a positive integer")
    if version > CONFIG_VERSION:
        logging.warning(
            "%s was written by a newer Vox Terminal (config_version %d); "
            "unrecognized settings are ignored.",
            path,
            version,
        )
        return raw
    while version < CONFIG_VERSION:
        raw = _MIGRATIONS[version](raw)
        version += 1
    return raw


def recover_config(path: Path = CONFIG_PATH) -> tuple[AppConfig, str | None]:
    """Load leniently; on failure set the file aside and fall back to defaults.

    Returns the config plus a user-facing message when recovery happened, so a
    menu-bar app can explain why its settings were reset instead of exiting.
    """

    try:
        return load_config(path, strict=False), None
    except Exception as exc:  # noqa: BLE001 - any load failure resets to defaults
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup_path = path.with_name(f"{path.name}.bad-{stamp}")
        try:
            path.replace(backup_path)
        except OSError as move_error:
            logging.error("Could not set aside invalid config %s: %s", path, move_error)
            return AppConfig(), (
                f"Settings could not be loaded ({exc}). Defaults are in use; fix or remove {path}."
            )
        logging.error("Invalid config moved to %s: %s", backup_path, exc)
        return AppConfig(), (
            f"Settings could not be loaded ({exc}). Defaults are in use, and the "
            f"previous file was saved as {backup_path}."
        )


_FIELD_TYPES: dict[str, tuple[type, ...]] = {
    "bool": (bool,),
    "int": (int,),
    "float": (int, float),
    "str": (str,),
    "str | None": (str, type(None)),
}


def _validate_field_types(config: AppConfig, path: Path) -> None:
    for config_field in fields(AppConfig):
        expected = _FIELD_TYPES.get(str(config_field.type))
        if expected is None:
            continue
        value = getattr(config, config_field.name)
        # bool is an int subclass; reject it for numeric settings.
        if isinstance(value, bool) and bool not in expected:
            valid = False
        else:
            valid = isinstance(value, expected)
        if not valid:
            names = " or ".join(
                "none" if kind is type(None) else kind.__name__ for kind in expected
            )
            raise ValueError(
                f"{path}: {config_field.name} must be {names}, not {type(value).__name__}"
            )


def validate_config(config: AppConfig, path: Path = CONFIG_PATH) -> None:
    _validate_field_types(config, path)
    if config.engine not in {"whisper", "parakeet"}:
        raise ValueError(f"{path}: engine must be 'whisper' or 'parakeet'")
    if config.hotkey not in SUPPORTED_HOTKEYS:
        raise ValueError(f"{path}: hotkey must be one of {', '.join(SUPPORTED_HOTKEYS)}")
    if config.parakeet_beam_size < 1 or config.parakeet_beam_size > 5:
        raise ValueError(f"{path}: parakeet_beam_size must be between 1 and 5")
    if config.parakeet_quantization_bits not in {0, 3, 4, 8}:
        raise ValueError(f"{path}: parakeet_quantization_bits must be 0, 3, 4, or 8")
    if config.mode not in {"hold", "toggle", "hybrid"}:
        raise ValueError(f"{path}: mode must be 'hold', 'toggle', or 'hybrid'")
    if config.paste_mode not in {"clipboard", "keystroke"}:
        raise ValueError(f"{path}: paste_mode must be 'clipboard' or 'keystroke'")
    if not 50 <= config.clipboard_restore_delay_ms <= 5_000:
        raise ValueError(f"{path}: clipboard_restore_delay_ms must be between 50 and 5000")
    if config.min_recording_ms < 0:
        raise ValueError(f"{path}: min_recording_ms must be non-negative")
    if config.max_recording_seconds <= 0:
        raise ValueError(f"{path}: max_recording_seconds must be positive")
    if config.silence_rms_threshold < 0:
        raise ValueError(f"{path}: silence_rms_threshold must be non-negative")
    if not isinstance(config.custom_vocabulary, tuple):
        raise ValueError(f"{path}: custom_vocabulary must be a list of strings")
    if not all(isinstance(term, str) and term.strip() for term in config.custom_vocabulary):
        raise ValueError(f"{path}: custom_vocabulary must contain only non-empty strings")
    if not isinstance(config.voice_commands_enabled, bool):
        raise ValueError(f"{path}: voice_commands_enabled must be a boolean")
    _validate_phrase_rules(config.replacement_rules, "replacement_rules", path)
    _validate_phrase_rules(
        config.voice_macros,
        "voice_macros",
        path,
        ignore_trailing_punctuation=True,
    )
    if config.history_size < 0:
        raise ValueError(f"{path}: history_size must be non-negative")
    if config.vad_silence_seconds <= 0:
        raise ValueError(f"{path}: vad_silence_seconds must be positive")
    if config.vad_min_speech_seconds < 0:
        raise ValueError(f"{path}: vad_min_speech_seconds must be non-negative")
    if config.vad_poll_seconds <= 0:
        raise ValueError(f"{path}: vad_poll_seconds must be positive")
    _validate_app_profiles(config.app_profiles, path)


# Fields rendered as TOML arrays after the scalar settings.
_LIST_FIELDS = ("custom_vocabulary", "replacement_rules", "voice_macros", "app_profiles")


def _toml_rules(rules: tuple[PhraseRule, ...]) -> str:
    return ", ".join(
        "{ spoken = "
        f"{json.dumps(rule.spoken, ensure_ascii=False)}, output = "
        f"{json.dumps(rule.output, ensure_ascii=False)} }}"
        for rule in rules
    )


def as_toml(config: AppConfig | None = None) -> str:
    config = config or AppConfig()
    values: dict[str, Any] = {
        config_field.name: getattr(config, config_field.name)
        for config_field in fields(AppConfig)
        if config_field.name not in _LIST_FIELDS
    }
    lines = [f"config_version = {CONFIG_VERSION}"]
    for key, value in values.items():
        if value is None:
            continue
        if isinstance(value, bool):
            rendered = "true" if value else "false"
        elif isinstance(value, int | float):
            rendered = str(value)
        else:
            rendered = json.dumps(value, ensure_ascii=False)
        lines.append(f"{key} = {rendered}")
    if config.custom_vocabulary:
        quoted = ", ".join(
            json.dumps(term, ensure_ascii=False) for term in config.custom_vocabulary
        )
        lines.append(f"custom_vocabulary = [{quoted}]")
    for key, rules in (
        ("replacement_rules", config.replacement_rules),
        ("voice_macros", config.voice_macros),
    ):
        if rules:
            lines.append(f"{key} = [{_toml_rules(rules)}]")
    # Tables must follow every top-level key.
    for profile in config.app_profiles:
        lines.extend(["", f"[app_profiles.{json.dumps(profile.bundle_id, ensure_ascii=False)}]"])
        if profile.paste_mode is not None:
            lines.append(f"paste_mode = {json.dumps(profile.paste_mode)}")
        for name in ("add_leading_space", "inline_voice_commands"):
            value = getattr(profile, name)
            if value is not None:
                lines.append(f"{name} = {'true' if value else 'false'}")
        if profile.replacement_rules:
            lines.append(f"replacement_rules = [{_toml_rules(profile.replacement_rules)}]")
    return "\n".join(lines) + "\n"


def save_config(config: AppConfig, path: Path = CONFIG_PATH) -> None:
    """Validate and atomically persist configuration without partial writes."""

    validate_config(config, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _backup_if_unknown_keys(path)
    atomic_write_text(path, as_toml(config))


def _unknown_keys(raw: dict[str, Any]) -> list[str]:
    allowed = {field.name for field in fields(AppConfig)} | {"config_version"}
    return sorted(set(raw) - allowed)


def _backup_if_unknown_keys(path: Path) -> None:
    """Keep settings written by another app version before rewriting them away."""

    try:
        with path.open("rb") as config_file:
            raw = tomllib.load(config_file)
    except (FileNotFoundError, tomllib.TOMLDecodeError):
        return
    if _unknown_keys(raw):
        backup_path = path.with_name(f"{path.name}.bak")
        shutil.copy2(path, backup_path)
        logging.warning("Backed up config with unknown keys to %s", backup_path)
