from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .network import install_runtime_network_policy, is_provisioning_process

# This must run before importing engine and Hugging Face-adjacent modules.
install_runtime_network_policy()

from .config import load_config  # noqa: E402
from .doctor import running_app_bundle  # noqa: E402
from .latency import LatencyHistory  # noqa: E402
from .paths import DEFAULT_PATHS  # noqa: E402

# Heavy audio, keyboard, and ML modules load lazily so --self-test, --doctor, and
# the model-download child start quickly. DictateService lives in .service.


def main() -> int:
    parser = argparse.ArgumentParser(description="Local macOS push-to-talk dictation")
    parser.add_argument(
        "--no-menubar",
        action="store_true",
        help="run as a foreground CLI service without the rumps menu bar",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="run local dependency and macOS permission diagnostics",
    )
    parser.add_argument(
        "--download-model",
        action="store_true",
        help="explicitly download the configured model in a temporary online process",
    )
    parser.add_argument(
        "--performance-audit",
        action="store_true",
        help="measure local latency, memory growth, and app bundle size",
    )
    parser.add_argument("--iterations", type=int, default=100, help=argparse.SUPPRESS)
    parser.add_argument("--app-path", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--provision-model",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--engine",
        choices=("whisper", "parakeet"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--model",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--language",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args()

    if args.self_test:
        return _self_test()

    from .logging_config import configure_logging

    configure_logging(
        foreground=(
            args.no_menubar
            or args.doctor
            or args.download_model
            or args.provision_model
            or args.performance_audit
        ),
        # The download child's output is captured to model-download.log by the
        # parent; writing the app log too would mean two processes rotating it.
        to_file=not args.provision_model,
    )

    if args.provision_model:
        if not is_provisioning_process():
            logging.error("Refusing unauthorized model provisioning process.")
            return 2
        if args.engine is None or args.model is None or args.language is None:
            logging.error("Provisioning requires an engine, model, and language.")
            return 2
        from .model_manager import provision_model

        try:
            provision_model(args.engine, args.model, args.language)
        except Exception as exc:  # noqa: BLE001 - CLI reports any failure as an exit code
            logging.error("Model download failed: %s", exc)
            return 1
        print("Model is available in the local cache.")
        return 0

    if args.doctor:
        from .doctor import main as doctor_main

        return doctor_main()

    if args.performance_audit:
        from .performance_audit import main as performance_main

        audit_args = ["--iterations", str(args.iterations)]
        # The audit's default is a repository-relative dist/ path, which does not
        # exist when the installed app runs it.
        app_path = args.app_path or running_app_bundle()
        if app_path is not None:
            audit_args.extend(["--app-path", str(app_path)])
        if args.json:
            audit_args.append("--json")
        return performance_main(audit_args)

    try:
        config = load_config(strict=False)
    except Exception as exc:  # noqa: BLE001 - CLI reports any failure as an exit code
        logging.error("Configuration error: %s", exc)
        return 2

    if args.download_model:
        from .model_manager import ModelManager

        manager = ModelManager(
            config.engine,
            config.selected_model,
            config.language,
        )
        try:
            manager.download()
        except Exception as exc:  # noqa: BLE001 - CLI reports any failure as an exit code
            logging.error("Model download failed: %s", exc)
            return 1
        print("Model is available in the local cache.")
        return 0

    if args.no_menubar:
        from .service import DictateService

        service = DictateService(
            config,
            latency_history=LatencyHistory(
                storage_path=DEFAULT_PATHS.latency_file,
                background=True,
            ),
        )
        return service.run_forever()

    from .controller import AppController
    from .menubar import DictateMenuBar

    try:
        controller = AppController()
    except Exception as exc:  # noqa: BLE001 - CLI reports any failure as an exit code
        logging.error("Configuration error: %s", exc)
        return 2
    try:
        DictateMenuBar(controller).run()
    except Exception as exc:
        logging.exception("Menu-bar event loop failed: %s", exc)
        controller.stop()
        return 1
    return 0


def _self_test() -> int:
    """Prove the bundle can import and run its native stack, fully offline.

    Release checks run this against the built app, so a PyInstaller collection
    gap (a missing Metal library or engine module) fails the build instead of
    the first dictation.
    """

    from . import __version__

    if __version__ == "0+unknown":
        logging.error("Vox Terminal package metadata is missing from the app bundle.")
        return 1
    try:
        import numpy as np

        from . import menubar, service, settings
        from .lightweight_imports import install_whisper_timing_shims
        from .mel import install_parakeet_librosa_shim

        del menubar, service, settings
        install_parakeet_librosa_shim()
        install_whisper_timing_shims()
        import mlx.core as mx
        import mlx_whisper
        import parakeet_mlx
        from parakeet_mlx.audio import PreprocessArgs, get_logmel

        del mlx_whisper, parakeet_mlx
        if not mx.metal.is_available():
            # Hosted CI VMs have no Metal GPU; still prove the compute path on CPU.
            logging.warning("Metal is unavailable; running the self-test kernel on CPU.")
            mx.set_default_device(mx.Device(mx.cpu))
        # A real kernel launch, then the mel front end both engines rely on.
        mx.eval(mx.sum(mx.arange(8, dtype=mx.float32)))
        preprocess = PreprocessArgs(
            sample_rate=16_000,
            normalize="per_feature",
            window_size=0.025,
            window_stride=0.01,
            window="hann",
            features=128,
            n_fft=512,
            dither=0.0,
        )
        mel = get_logmel(mx.array(np.zeros(16_000, dtype=np.float32)), preprocess)
        mx.eval(mel)
    except Exception:
        logging.exception("Vox Terminal app bundle self-test failed.")
        return 1
    print(f"Vox Terminal {__version__} app bundle self-test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
