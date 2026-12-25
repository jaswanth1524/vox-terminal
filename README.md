# Vox Terminal

Vox Terminal is a fast, local dictation app for Apple-Silicon Macs. Hold the
**Right Option** key, speak, release it, and the transcript is pasted into the
focused terminal, editor, browser, or text field.

- Local MLX speech recognition; no remote transcription API
- About 400 ms warm inference on the repository benchmark
- Menu-bar controls, settings, diagnostics, history, and performance reports
- English-first Parakeet default with optional multilingual Whisper
- Exact voice commands and pronunciation replacements for both engines
- Audio and transcript history remain in memory

Normal use is forced offline. The only network operation is the model download
that you explicitly approve during setup.

## Requirements

- macOS 13 or newer
- Apple Silicon (`arm64`)
- Approximately 3 GB of free disk space for the app and selected speech model

Intel Macs, Linux, and Windows are not supported. Speech models are not bundled
inside the app or release archive.

## Install Vox Terminal

### Option 1: Download a release

Download the macOS arm64 ZIP and matching `.sha256` file from
[GitHub Releases](https://github.com/jaswanth1524/vox-terminal/releases). Keep
both files in the same directory.

Verify the archive before extracting it. Replace `<version>` with the downloaded
version:

```sh
cd ~/Downloads
shasum -a 256 -c Vox-Terminal-<version>-macOS-arm64.sha256
ditto -x -k Vox-Terminal-<version>-macOS-arm64.zip .
```

Install it in your personal Applications folder:

```sh
mkdir -p "$HOME/Applications"
ditto "Vox Terminal.app" "$HOME/Applications/Vox Terminal.app"
open "$HOME/Applications/Vox Terminal.app"
```

This project uses `~/Applications`, which is different from the system-wide
`/Applications` folder shown in Finder's sidebar. Reveal the installed app with:

```sh
open -R "$HOME/Applications/Vox Terminal.app"
```

### Option 2: Build from source

Building requires Python 3.11+, [`uv`](https://docs.astral.sh/uv/) 0.8.11+,
and `librsvg` for the app icon. PortAudio is only needed if `sounddevice` cannot
open an input device.

```sh
git clone https://github.com/jaswanth1524/vox-terminal.git
cd vox-terminal
brew install librsvg
make setup
make verify
make install
```

If setup reports an audio-backend error, run `brew install portaudio` and retry.
`make install` builds and ad-hoc signs the app, then copies it to
`~/Applications/Vox Terminal.app`.

## First Launch

1. Launch `~/Applications/Vox Terminal.app`.
2. If Gatekeeper blocks an ad-hoc-signed build, control-click the app, choose
   **Open**, and confirm it under **System Settings → Privacy & Security**.
3. Approve the one-time speech-model download when prompted (or choose
   **Later** and use **Download Speech Model…** from the menu).
4. Grant the app the three macOS permissions below. After each **Grant…**,
   Vox Terminal notices the change and walks you to the next missing
   permission; once Accessibility or Input Monitoring is allowed it offers to
   relaunch itself, which event taps require.

The model may take several minutes to download. Later launches load only the
cached local model and do not contact external services.

## Required macOS Permissions

Open **System Settings → Privacy & Security** and grant the exact installed app:

| Permission | Why it is required |
| --- | --- |
| Microphone | Records audio while dictation is active |
| Accessibility | Pastes the finished transcript with Command-V |
| Input Monitoring | Detects the global Right Option hotkey |

The permission target must be:

```text
/Users/<your-user>/Applications/Vox Terminal.app
```

When using the installed app, do not grant permissions to the repository's
`dist/` copy, Terminal, or `.venv` Python. Those are only relevant when running
the developer CLI.

## Using the App

Vox Terminal runs in the menu bar and does not open a Dock window.

1. Focus the field where text should appear.
2. Hold **Right Option**; the icon changes to 🔴.
3. Speak normally.
4. Release **Right Option**; the icon changes to ⏳ while transcribing.
5. The transcript is pasted and the icon returns to 🎙️.

Press **Esc** while recording to discard the recording without transcribing it
(Esc is swallowed while recording when Accessibility is granted, so the focused
app never sees it; otherwise it also reaches the app). Consecutive dictations into the same
app within 30 seconds are joined with a space; a continuation that starts with a
common function word ("And", "The", "To", ...) is lowercased when the previous
dictation did not end a sentence. Say **"delete that"** (or "scratch
that") on its own, or choose **Undo Last Dictation**, to remove the previous
dictation; undo only runs in the same app within a minute, and refuses
multi-line text or emoji, where Backspace counts are unreliable. A refused
undo shows a notification explaining why rather than an error.

Menu-bar states:

- 🎙️ Ready
- 🔴 Recording
- ⏳ Loading or transcribing
- ⚠️ Setup or permission problem

The menu also provides Settings, Diagnostics, Logs, transcript History, Clear
History, Performance Report (which includes lifetime dictation count and minutes of
audio, numbers only), Reset Performance Data, Start at Login, and Quit.
History is kept only in memory and is cleared when the app quits; saving
Settings keeps it. A transcript is added to History before it is pasted,
so text that could not be pasted is still recoverable there.

Pressing Right Option while an earlier dictation is still transcribing starts a
new recording; transcripts are pasted in the order they were spoken.

## Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| App is not visible in Applications | It is in the personal folder | Run `open -R "$HOME/Applications/Vox Terminal.app"` |
| Right Option does nothing | Input Monitoring or Accessibility is stale | Remove and re-add the exact installed app, enable both permissions, then relaunch |
| Recording starts but audio fails | Microphone permission is missing | Enable Microphone and relaunch |
| Transcription finishes but text is not pasted | Accessibility is missing | Enable Accessibility for the installed app |
| ⚠️ remains after launch | Model or configuration needs attention | Choose **Run Diagnostics** and **Open Logs** from the menu |
| "Settings Were Reset" alert at launch | `config.toml` could not be read | Defaults are in use; the old file was saved as `config.toml.bad-<timestamp>` next to it |
| Recording stops on its own with a microphone warning | The input device stopped delivering audio | Reconnect the device or pick another input in macOS Sound settings |
| Hotkey fails in a password field | macOS Secure Input is active | Focus a normal text field and retry |

Local ad-hoc builds receive a new macOS code identity when rebuilt. Old privacy
toggles may still look enabled even though they no longer match the executable.
Quit the app, remove its old Accessibility and Input Monitoring entries, and
re-add `~/Applications/Vox Terminal.app`.

If macOS retains stale permission records, reset only Vox Terminal, then re-add
the permissions and restart the Mac:

```sh
tccutil reset Accessibility com.jaswanth.voxterminal
tccutil reset ListenEvent com.jaswanth.voxterminal
tccutil reset Microphone com.jaswanth.voxterminal
```

Logs are stored under `~/Library/Logs/Vox Terminal/`, with uncaught crashes in
`crash.log` beside them. The app's **Open Logs** menu item opens the folder.

## Settings and Configuration

Use **Settings…** in the menu bar for common options, including auto-stop
silence and minimum speech, the maximum recording length, and the clipboard
restore delay. Only switching the speech engine reloads the model (the button
then reads **Save & Restart**); every other change, including the hotkey and
Whisper language or vocabulary, applies immediately. Advanced settings live at
`~/.config/dictate/config.toml`:

```toml
engine = "parakeet"
mode = "hold"
parakeet_model = "mlx-community/parakeet-tdt-0.6b-v2"
parakeet_beam_size = 2
parakeet_quantization_bits = 3
language = "en"
sounds = true
paste_mode = "clipboard"
restore_clipboard = true
voice_commands_enabled = true
replacement_rules = [{ spoken = "cube control", output = "kubectl" }]
voice_macros = [{ spoken = "insert my email", output = "me@example.com" }]
vad_auto_stop = true
vad_silence_seconds = 1.0
```

Parakeet is the fast English default. Select Whisper for multilingual or
accuracy-first dictation. Only the selected engine is loaded into memory.
Switching to an engine whose model is not downloaded asks before downloading;
your current settings keep working until the download finishes.

`custom_vocabulary = ["Codex", "kubectl"]` biases Whisper toward those terms.
Parakeet ignores it; use `replacement_rules` to correct Parakeet output.

The file carries a `config_version`. Keys written by a newer Vox Terminal are
ignored with a log warning, and Settings keeps a `config.toml.bak` copy before
rewriting such a file.

`hotkey` selects the dictation key: `right_option` (default), `right_command`,
`right_control`, `right_shift`, `f13`, `f14`, or `f15`. Choose another key if
Right Option types accented characters on your keyboard layout.

`mode = "hold"` records while the hotkey is held. With `mode = "toggle"`, press
once to start and again to stop; streaming voice activity detection can also
stop after trailing silence. `mode = "hybrid"` does both: a quick tap latches
recording on (stopped by the next press or by silence), while holding the key
behaves like hold mode.

`input_device` picks a microphone by its macOS name; empty uses the system
default. The device list is refreshed before every recording, so headsets that
connect after launch are picked up. `keep_microphone_open = true` keeps the
input stream running with a 0.3-second pre-roll so the first syllable is never
clipped; macOS then shows its microphone indicator the whole time Vox Terminal
runs. It is off by default. If you leave `input_device` empty, the kept-open
stream follows macOS when the default input changes (it reopens before the next
recording); a named device is used as long as it stays connected. The start
sound can be audible in the recording.

While recording, the menu-bar icon shows a live input level after 🔴.
`live_preview = true` (Parakeet only, off by default) shows an approximate
transcript in a small floating panel while you speak. The pasted text still
comes from a full pass over the recording, so it is unaffected. The preview uses
extra GPU time while you speak and stops updating after 30 seconds. Releasing
the hotkey never waits for the preview: if a preview update is mid-step, the
final pass starts as soon as that step ends.

### App profiles

Profiles change behaviour per app, matched by bundle identifier. In Settings,
list one app per line; **Last app** shows the bundle id of the app you were in
when you opened Settings:

```text
com.apple.Terminal: paste=keystroke, space=off
com.tinyspeck.slackmacgap: inline=on
```

| Option | Values | Effect |
| --- | --- | --- |
| `paste` | `clipboard`, `keystroke` | paste mode for that app |
| `space` | `auto` (default), `off`, `always` | leading space between consecutive dictations |
| `inline` | `on`, `off` | mid-sentence voice commands for that app |

Per-app replacement rules are set in `config.toml` and override global rules
with the same spoken phrase; Settings keeps them when you save:

```toml
[app_profiles."com.apple.Terminal"]
paste_mode = "keystroke"
add_leading_space = false
replacement_rules = [{ spoken = "get pods", output = "kubectl get pods" }]
```

Bundle identifiers stay in `config.toml`; they are never written to
performance data or logs.

### Voice commands and replacements

Set `inline_voice_commands = true` (Settings: **Inline commands**, off by
default) to also use commands inside a sentence:

| Say | Result |
| --- | --- |
| `comma`, `period`/`full stop`, `question mark`, `exclamation mark`, `colon`, `semicolon`, `ellipsis` | the mark, attached to the previous word |
| `new line`, `new paragraph` | a line or paragraph break |
| `open paren` … `close paren`, `open quote` … `close quote` | `(…)`, `"…"` hugging the words inside |
| `hyphen`, `no space` | joins the neighbouring words: `e-mail`, `foobar` |
| `dash` | ` — ` |
| `capitalize <word>`, `all caps <word>` | `Word`, `WORD` |

So "hello comma new line open paren see you close paren" becomes
`hello,` / `(see you)` on two lines. It cannot tell "the period of time" from a
command, which is why it is opt-in.

Voice commands match only a complete utterance, ignoring capitalization and
trailing sentence punctuation. Built-in commands include `new line`,
`new paragraph`, `tab`, quote marks, parentheses, `dash`, `hyphen`,
`ellipsis`, and common punctuation. Say `literal`
before a phrase to bypass commands and replacements, such as
`literal new paragraph`.

Replacement rules correct recognized phrases before they are pasted, for
example `cube control` → `kubectl`. Custom voice macros also require a complete
utterance and override built-in commands. Settings accepts one rule per line as
`spoken => output`; use `\n`, `\r`, `\s`, `\t`, `\uXXXX`, and `\\` for
newlines, carriage returns, spaces, tabs, other characters, and backslashes. Use `\s` when leading or trailing spaces must be preserved.
An output may end with key presses: `{return}` (or `{enter}`) and `{tab}`, for
example `send it => Thanks!{return}` or `submit => {return}`. The keys are
pressed after the text is pasted, and only at the end of an output, so a
Return can never land between two pastes. A dictation that pressed keys cannot
be undone. In Keystroke paste mode, line breaks and tabs are sent as real
Return and Tab keys.
Rules and macro output are stored locally as plaintext in the existing config
file. Each list accepts up to 100 rules, with spoken phrases capped at 128
canonical normalized characters to keep matching latency predictable. Spoken
phrases must contain at least one letter or number.

## Privacy and Offline Operation

- Audio stays in memory and is never written to disk. With
  `keep_microphone_open` enabled, the last 0.3 seconds of microphone input are
  continuously held in memory (and overwritten) between dictations.
- Transcript history is process-local and is never uploaded.
- Clipboard pasting briefly places the transcript on the pasteboard, marked
  transient and concealed so clipboard managers skip it, then restores every
  item you had copied (including images and files). The restore waits
  `clipboard_restore_delay_ms` (300 by default), and 1 second for Electron apps
  and remote-desktop clients, which read the clipboard late.
- Performance history contains numeric timings, not audio or transcript text.
- Normal runtime installs a Python audit-hook guard that rejects outbound
  sockets opened from Python code. It does not cover native libraries or
  child processes.
- There is no telemetry, analytics, update check, remote transcription API, or
  crash-reporting service.
- A separate, single-use provisioning process is allowed online only after you
  approve a missing-model download.

## Development

Common commands:

```sh
make setup       # validate the Mac and synchronize uv.lock
make lint        # run Ruff lint and format checks
make typecheck   # run Pyright
make test        # run deterministic unit tests
make coverage    # run tests with the branch-coverage floor
make check       # lint, typecheck, coverage, and lockfile check (offline)
make audit       # scan locked dependencies for known vulnerabilities (online)
make crash-check # repeat fault-injected crash-boundary tests
make benchmark   # compare cached Whisper and Parakeet models offline
make performance # audit latency, memory growth, and bundle size
make app         # build and sign dist/Vox Terminal.app (ad-hoc by default)
make verify      # run all source and frozen-bundle gates
make install     # copy the signed app to ~/Applications without re-signing
make release     # create ZIP, checksum, dependency report, and SPDX SBOM
```

Developer CLI commands:

```sh
uv run python -m dictate --no-menubar
uv run python -m dictate --doctor
uv run python -m dictate --download-model
```

The default suite must remain deterministic and offline:

```sh
uv run python -m unittest discover -s tests
```

The real MLX integration is opt-in and requires a cached model:

```sh
DICTATE_RUN_MLX_TESTS=1 uv run python -m unittest tests.test_transcriber
```

The release gates are 500/750 ms p50/p95 inference, 1.5 GiB physical memory,
100 MiB memory growth over 100 dictations, and a 300 MiB app bundle. CI builds
on a hosted macOS arm64 runner from the frozen `uv.lock`.

## Publishing Releases

`pyproject.toml` is the single version source. A `v<version>` tag runs the release
workflow and produces a versioned ZIP, SHA-256 checksum, dependency report, SPDX
2.3 SBOM, and GitHub provenance attestation.

Notarization accepts either an App Store Connect API key
(`APP_STORE_CONNECT_KEY_ID`, `APP_STORE_CONNECT_ISSUER_ID`,
`APP_STORE_CONNECT_KEY_BASE64`, preferred) or Apple ID credentials, alongside the
Developer ID certificate secrets. The SPDX SBOM lists every bundled package with
its SPDX license, the SHA-256 of the exact locked wheel or source archive, the
bundled CPython runtime, and the release ZIP's checksum, and it is attested with
the release.

Without Apple credentials, a tag push fails unless the `ALLOW_ADHOC_RELEASE`
repository variable is `true`, because Gatekeeper blocks ad-hoc builds for
users. Developer ID signing and notarization require all Apple secrets
documented in `.github/workflows/release.yml`; partial configuration fails the
release instead of publishing an ambiguously signed build. Signing applies
`scripts/entitlements.plist` (microphone access under the hardened runtime).
