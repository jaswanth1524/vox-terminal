from pathlib import Path
import os
import tomllib

from PyInstaller.utils.hooks import collect_all, copy_metadata


ROOT = Path(SPECPATH)
with (ROOT / "pyproject.toml").open("rb") as project_file:
    APP_VERSION = tomllib.load(project_file)["project"]["version"]

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

datas = copy_metadata("vox-terminal")
binaries = []
hiddenimports = []
for package in ("mlx", "mlx_whisper", "parakeet_mlx"):
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas.extend(package_datas)
    binaries.extend(package_binaries)
    hiddenimports.extend(package_hidden)
hiddenimports.extend(["pynput.keyboard._darwin", "pynput.mouse._darwin"])
# C++ headers and CMake files from the MLX wheel are only for building
# extensions against it; the app never compiles anything.
datas = [
    (source, dest)
    for source, dest in datas
    if not (dest.startswith("mlx/include") or "/cmake" in dest or dest.startswith("mlx/share"))
]

analysis = Analysis(
    [str(ROOT / "scripts" / "vox_terminal_app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=[
        # Pulled in only as optional imports (image support, CLI tooling,
        # packaging); nothing in the app uses them.
        "PIL",
        "pygments",
        "rich",
        "setuptools",
        "tkinter",
        "typer",
        "librosa",
        "llvmlite",
        "numba",
        "scipy",
        "silero_vad",
        "sklearn",
        "torch",
        "torchaudio",
        "torchgen",
    ],
    noarchive=False,
)
python_archive = PYZ(analysis.pure)
executable = EXE(
    python_archive,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="Vox Terminal",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    target_arch="arm64",
)
collection = COLLECT(
    executable,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="Vox Terminal",
)
app = BUNDLE(
    collection,
    name="Vox Terminal.app",
    icon=str(ROOT / "build" / "VoxTerminal.icns"),
    bundle_identifier="com.jaswanth.voxterminal",
    info_plist={
        "CFBundleDisplayName": "Vox Terminal",
        "CFBundleShortVersionString": APP_VERSION,
        "CFBundleVersion": APP_VERSION,
        "LSMinimumSystemVersion": "13.0",
        "LSUIElement": True,
        "NSHighResolutionCapable": True,
        "NSMicrophoneUsageDescription": (
            "Vox Terminal records speech only while dictation is active. "
            "Audio stays on this Mac."
        ),
    },
)
