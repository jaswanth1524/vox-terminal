# Repository Guidelines

## Project Structure & Module Organization

Vox Terminal is a Python 3.11, Apple-Silicon macOS menu-bar app. Keep the layout predictable:

- `dictate/` contains the app controller, audio, engine adapters, latency instrumentation, injection, configuration, and UI modules.
- `tests/` mirrors behavior with deterministic `unittest` coverage; audio fixtures live in `tests/fixtures/`.
- `assets/` contains app artwork, while `scripts/` contains setup, packaging, and benchmark helpers.

Keep implementation out of the repository root except for standard entry points such as `Makefile`, `pyproject.toml`, and the app bundle spec.

## Build, Test, and Development Commands

- `make setup` validates macOS/arm64 and synchronizes `uv.lock` in frozen mode.
- `make lint` runs Ruff lint and format checks without rewriting files (`uv run --group dev ruff format .` fixes formatting); `make typecheck` runs Pyright.
- `make test` runs the complete unit suite; `make coverage` adds the branch-coverage floor.
- `make check` runs the offline source gates (lint, typecheck, coverage, `uv lock --check`); `make audit` scans locked dependencies online.
- `make benchmark` runs the offline engine-promotion gate.
- `make app` builds `dist/Vox Terminal.app`; `make install` copies the signed app to `~/Applications` without re-signing.
- `make verify` runs `make check` plus the bundle release gates; `make performance` audits a cached model's latency and memory.
- `make release` emits the versioned ZIP, checksum, dependency report, and SPDX JSON SBOM.
- `uv run python -m dictate --no-menubar` runs the foreground debugging service.

## Coding Style & Naming Conventions

Use four-space indentation, Python type hints, `snake_case` functions/modules, and `PascalCase` classes. Keep UI code on the macOS main thread and isolate system/ML dependencies behind injectable interfaces. Run Ruff before submitting changes.

## Testing Guidelines

Name tests `tests/test_<behavior>.py`. Mock microphones, keyboard listeners, model backends, network calls, and macOS services. The default suite must remain offline and deterministic; MLX integration is opt-in with `DICTATE_RUN_MLX_TESTS=1`.

## Commit & Pull Request Guidelines

History uses Conventional Commit-style subjects such as `feat: add VAD auto-stop`. Keep subjects concise and imperative. Pull requests need a summary, validation commands, linked issues when relevant, and screenshots or terminal evidence for user-visible changes.

## Security & Configuration Tips

Never commit recordings, transcripts, latency reports, credentials, model caches, `.venv`, `build/`, or `dist/`. Normal runtime must stay offline; network access is allowed only after explicit user action for model provisioning. Preserve the existing config path and migration behavior.
Runtime performance data belongs under `~/Library/Application Support/Vox Terminal/` and must contain numeric timings only—never audio, transcript text, prompts, or application names.
Keep release signing secrets in GitHub Actions only. `pyproject.toml` is the single version source; a release tag must be `v<project version>`.
