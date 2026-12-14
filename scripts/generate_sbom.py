#!/usr/bin/env python3
"""Generate an SPDX 2.3 JSON inventory for the frozen app bundle."""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import platform
import re
import tomllib
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_APP = ROOT / "dist" / "Vox Terminal.app"
DEFAULT_ANALYSIS = ROOT / "build" / "VoxTerminal" / "PYZ-00.toc"
DEFAULT_LOCK = ROOT / "uv.lock"
PROJECT_URL = "https://github.com/jaswanth1524/vox-terminal"
# Trove classifiers that name exactly one SPDX license. Ambiguous ones such as
# "BSD License" stay NOASSERTION, with the classifier kept as a comment.
CLASSIFIER_LICENSES = {
    "License :: OSI Approved :: MIT License": "MIT",
    "License :: OSI Approved :: Apache Software License": "Apache-2.0",
    "License :: OSI Approved :: ISC License (ISCL)": "ISC",
    "License :: OSI Approved :: Mozilla Public License 2.0 (MPL 2.0)": "MPL-2.0",
    "License :: OSI Approved :: Python Software Foundation License": "PSF-2.0",
}
_SPDX_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.+-]*$")
LICENSE_TITLES = {"MIT License": "MIT", "Apache License 2.0": "Apache-2.0"}
_KNOWN_SPDX_IDS = {
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "LGPL-3.0-only",
    "LGPL-3.0-or-later",
    "MPL-2.0",
    "PSF-2.0",
    "0BSD",
    "Unlicense",
    "Zlib",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, default=DEFAULT_APP)
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--archive", type=Path, help="release ZIP to checksum")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    document = build_sbom(args.app, args.analysis, lock=args.lock, archive=args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(f"Wrote SPDX SBOM: {args.output}")
    return 0


def build_sbom(
    app: Path,
    analysis: Path,
    *,
    lock: Path | None = None,
    archive: Path | None = None,
) -> dict[str, object]:
    if not app.is_dir():
        raise FileNotFoundError(f"App bundle not found: {app}")
    if not analysis.is_file():
        raise FileNotFoundError(f"PyInstaller analysis not found: {analysis}")

    distribution_names = _analyzed_distributions(analysis)
    distribution_names.update(_bundled_module_distributions(app))
    distribution_names.update(_bundled_metadata_names(app))
    distribution_names.add("vox-terminal")

    wheels = _locked_wheels(lock) if lock is not None and lock.is_file() else {}
    packages = [
        _package_record(name, wheels) for name in sorted(distribution_names, key=str.casefold)
    ]
    project = next(package for package in packages if package["name"] == "vox-terminal")
    project["downloadLocation"] = PROJECT_URL
    if archive is not None:
        project["packageFileName"] = archive.name
        project["checksums"] = [{"algorithm": "SHA256", "checksumValue": _sha256(archive)}]
    runtime = _python_runtime_record(app)
    if runtime is not None:
        packages.append(runtime)
    package_ids = {str(package["name"]): str(package["SPDXID"]) for package in packages}
    project_id = package_ids["vox-terminal"]
    fingerprint = hashlib.sha256(
        "\n".join(f"{package['name']}=={package['versionInfo']}" for package in packages).encode()
    ).hexdigest()[:16]
    project_version = next(
        str(package["versionInfo"]) for package in packages if package["name"] == "vox-terminal"
    )
    namespace = f"https://github.com/jaswanth1524/vox-terminal/spdx/{project_version}/{fingerprint}"
    relationships = [
        {
            "spdxElementId": "SPDXRef-DOCUMENT",
            "relationshipType": "DESCRIBES",
            "relatedSpdxElement": project_id,
        }
    ]
    relationships.extend(
        {
            "spdxElementId": project_id,
            "relationshipType": "DEPENDS_ON",
            "relatedSpdxElement": str(package["SPDXID"]),
        }
        for package in packages
        if package["name"] != "vox-terminal"
    )
    return {
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"Vox-Terminal-{project_version}-macOS-arm64",
        "documentNamespace": namespace,
        "creationInfo": {
            "created": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            "creators": ["Tool: Vox Terminal SPDX generator"],
        },
        "documentDescribes": [project_id],
        "packages": packages,
        "relationships": relationships,
    }


def _analyzed_distributions(analysis: Path) -> set[str]:
    pyz_toc = ast.literal_eval(analysis.read_text())
    module_names = {entry[0].partition(".")[0] for entry in pyz_toc[1]}
    package_map = metadata.packages_distributions()
    return {
        distribution
        for module_name in module_names
        for distribution in package_map.get(module_name, ())
    }


def _bundled_metadata_names(app: Path) -> set[str]:
    names: set[str] = set()
    for root in (
        app / "Contents" / "Frameworks",
        app / "Contents" / "Resources",
    ):
        for metadata_dir in root.glob("*.dist-info"):
            metadata_file = metadata_dir / "METADATA"
            if not metadata_file.is_file():
                continue
            for line in metadata_file.read_text(errors="replace").splitlines():
                if line.startswith("Name: "):
                    names.add(line.removeprefix("Name: ").strip())
                    break
    return names


def _bundled_module_distributions(app: Path) -> set[str]:
    package_map = metadata.packages_distributions()
    module_names: set[str] = set()
    for root in (
        app / "Contents" / "Frameworks",
        app / "Contents" / "Resources",
    ):
        for item in root.iterdir():
            if item.name.endswith(".dist-info"):
                continue
            module_names.add(item.name.partition(".")[0])
    return {
        distribution
        for module_name in module_names
        for distribution in package_map.get(module_name, ())
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _locked_wheels(lock: Path) -> dict[tuple[str, str], list[dict[str, str]]]:
    """(name, version) -> wheel and sdist entries with url and hash from uv.lock."""

    data = tomllib.loads(lock.read_text(encoding="utf-8"))
    result: dict[tuple[str, str], list[dict[str, str]]] = {}
    for package in data.get("package", []):
        entries = list(package.get("wheels", []))
        if "sdist" in package:
            entries.append(package["sdist"])
        key = (_canonical(package["name"]), str(package.get("version", "")))
        result[key] = [entry for entry in entries if "url" in entry and "hash" in entry]
    return result


def wheel_tags(filename: str) -> set[str]:
    """Expand a wheel filename's compressed tag set (e.g. py2.py3-none-any)."""

    stem = filename.removesuffix(".whl")
    parts = stem.split("-")
    if len(parts) < 5:
        return set()
    python, abi, plat = parts[-3], parts[-2], parts[-1]
    return {
        "-".join(combo)
        for combo in itertools.product(python.split("."), abi.split("."), plat.split("."))
    }


def matching_artifact(
    installed_tags: set[str], entries: list[dict[str, str]]
) -> dict[str, str] | None:
    """The locked wheel this environment installed, by its compatibility tags."""

    for entry in entries:
        filename = entry["url"].rsplit("/", 1)[-1]
        if filename.endswith(".whl") and installed_tags & wheel_tags(filename):
            return entry
    # Built locally from the locked source archive (no matching wheel published).
    return next((entry for entry in entries if not entry["url"].endswith(".whl")), None)


def declared_license(distribution_metadata: object) -> tuple[str, str | None]:
    """SPDX license expression and an optional comment for ambiguous metadata."""

    get = distribution_metadata.get  # type: ignore[attr-defined]
    get_all = distribution_metadata.get_all  # type: ignore[attr-defined]
    expression = (get("License-Expression") or "").strip()
    if expression:
        return expression, None
    license_field = (get("License") or "").strip()
    if is_known_spdx_expression(license_field):
        return license_field, None
    # Some packages paste the whole license text; trust only an exact title line.
    first_line = license_field.splitlines()[0].strip() if license_field else ""
    if first_line in LICENSE_TITLES:
        return LICENSE_TITLES[first_line], None
    classifiers = [c for c in (get_all("Classifier") or []) if c.startswith("License ::")]
    mapped = {CLASSIFIER_LICENSES[c] for c in classifiers if c in CLASSIFIER_LICENSES}
    if len(mapped) == 1:
        return mapped.pop(), None
    comment = "; ".join(classifiers) or license_field or None
    return "NOASSERTION", (f"Declared: {comment}" if comment else None)


def is_known_spdx_expression(text: str) -> bool:
    """True for expressions such as "MIT" or "MPL-2.0 AND MIT" built from known ids."""

    tokens = text.replace("(", " ").replace(")", " ").split()
    if not tokens:
        return False
    for index, token in enumerate(tokens):
        if index % 2:
            if token not in {"AND", "OR"}:
                return False
        elif not (_SPDX_ID.match(token) and token in _KNOWN_SPDX_IDS):
            return False
    return len(tokens) % 2 == 1


def license_from_texts(license_text: str, source_header: str = "") -> str | None:
    """Recognize a few standard license texts shipped in a package's dist-info."""

    text = " ".join(license_text.split())
    if (
        "Redistributions of source code must retain" in text
        and "Redistributions in binary form must reproduce" in text
    ):
        return "BSD-3-Clause" if "Neither the name" in text else "BSD-2-Clause"
    if "GNU LESSER GENERAL PUBLIC LICENSE" in text and "Version 3" in text:
        # The license text never says "or later"; the project's own notice does.
        header = " ".join(line.strip().lstrip("#*").strip() for line in source_header.splitlines())
        return "LGPL-3.0-or-later" if "any later version" in header else "LGPL-3.0-only"
    return None


def _license_from_distribution(distribution: metadata.Distribution) -> str | None:
    files = list(distribution.files or [])
    texts = [
        file.read_text() or ""
        for file in files
        if any(word in file.name.upper() for word in ("LICENSE", "LICENCE", "COPYING"))
    ]
    if not texts:
        return None
    header = next(
        (
            "".join((file.read_text() or "").splitlines(keepends=True)[:30])
            for file in files
            if file.name == "__init__.py" and len(file.parts) == 2
        ),
        "",
    )
    for text in texts:
        found = license_from_texts(text, header)
        if found is not None:
            return found
    return None


def _python_runtime_record(app: Path) -> dict[str, object] | None:
    version = platform.python_version()
    major_minor = ".".join(version.split(".")[:2])
    library = app / "Contents" / "Frameworks" / f"libpython{major_minor}.dylib"
    if not library.is_file():
        return None
    return {
        "name": "cpython",
        "SPDXID": f"SPDXRef-Package-cpython-{version}",
        "versionInfo": version,
        "downloadLocation": "https://www.python.org/downloads/",
        "filesAnalyzed": False,
        "licenseConcluded": "NOASSERTION",
        "licenseDeclared": "PSF-2.0",
        "copyrightText": "NOASSERTION",
        "primaryPackagePurpose": "LIBRARY",
        "packageFileName": library.name,
        "checksums": [{"algorithm": "SHA256", "checksumValue": _sha256(library)}],
        "externalRefs": [
            {
                "referenceCategory": "PACKAGE-MANAGER",
                "referenceType": "purl",
                "referenceLocator": f"pkg:generic/cpython@{version}",
            }
        ],
    }


def _package_record(
    name: str, wheels: dict[tuple[str, str], list[dict[str, str]]] | None = None
) -> dict[str, object]:
    distribution = metadata.distribution(name)
    canonical_name = _canonical(distribution.metadata["Name"])
    version = distribution.version
    package_id = "SPDXRef-Package-" + re.sub(
        r"[^A-Za-z0-9.-]",
        "-",
        f"{canonical_name}-{version}",
    )
    license_declared, license_comment = declared_license(distribution.metadata)
    if license_declared == "NOASSERTION":
        from_files = _license_from_distribution(distribution)
        if from_files is not None:
            license_declared = from_files
            license_comment = f"Identified from the bundled license text; {license_comment}"
    installed_tags = {
        line.removeprefix("Tag: ").strip()
        for line in (distribution.read_text("WHEEL") or "").splitlines()
        if line.startswith("Tag: ")
    }
    artifact = matching_artifact(installed_tags, (wheels or {}).get((canonical_name, version), []))
    record: dict[str, object] = {
        "name": canonical_name,
        "SPDXID": package_id,
        "versionInfo": version,
        "downloadLocation": artifact["url"] if artifact else "NOASSERTION",
        "filesAnalyzed": False,
        "licenseConcluded": "NOASSERTION",
        "licenseDeclared": license_declared,
        "copyrightText": "NOASSERTION",
        "primaryPackagePurpose": ("APPLICATION" if canonical_name == "vox-terminal" else "LIBRARY"),
        "externalRefs": [
            {
                "referenceCategory": "PACKAGE-MANAGER",
                "referenceType": "purl",
                "referenceLocator": f"pkg:pypi/{quote(canonical_name)}@{quote(version)}",
            }
        ],
    }
    if artifact is not None:
        algorithm, _, value = artifact["hash"].partition(":")
        record["packageFileName"] = artifact["url"].rsplit("/", 1)[-1]
        record["checksums"] = [{"algorithm": algorithm.upper(), "checksumValue": value}]
    if license_comment:
        record["licenseComments"] = license_comment
    return record


if __name__ == "__main__":
    raise SystemExit(main())
