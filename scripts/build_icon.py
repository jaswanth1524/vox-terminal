from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets" / "app-icon.svg"
BUILD = ROOT / "build"
# Rendered from SOURCE by `make icon-master`, so builds need no SVG renderer.
MASTER = ROOT / "assets" / "app-icon-1024.png"
MASTER_SOURCE_HASH = ROOT / "assets" / "app-icon-1024.svg.sha256"
OUTPUT = BUILD / "VoxTerminal.icns"


def main() -> int:
    source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if source_hash != MASTER_SOURCE_HASH.read_text(encoding="utf-8").strip():
        raise SystemExit("assets/app-icon.svg changed; run `make icon-master` (needs librsvg).")
    BUILD.mkdir(parents=True, exist_ok=True)
    with Image.open(MASTER) as image:
        image.save(
            OUTPUT,
            format="ICNS",
            sizes=[
                (16, 16),
                (32, 32),
                (64, 64),
                (128, 128),
                (256, 256),
                (512, 512),
                (1024, 1024),
            ],
        )
    print(f"Built {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
