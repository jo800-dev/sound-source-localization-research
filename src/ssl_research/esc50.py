"""Acquire and verify the official ESC-50 files. No network by default."""

import argparse
import csv
import hashlib
import json
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile

import soundfile as sf

from .runs import sha256, write_json

REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
ZIP_URL = f"https://codeload.github.com/karolpiczak/ESC-50/zip/{REVISION}"
TREE_URL = f"https://api.github.com/repos/karolpiczak/ESC-50/git/trees/{REVISION}?recursive=1"
# Digest over sorted path to Git blob ID mapping from the official GitHub tree.
INDEX_SHA256 = "73bbaa61bf36432662c0a65b2e8316b635cf5a595b52cca77b807cd6b69d81f1"


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file():
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        tmp = Path(staging) / dest.name
        subprocess.run(
            ["curl", "-fSL", "--connect-timeout", "30", "--retry", "3", "-o", str(tmp), url],
            check=True,
        )
        tmp.rename(dest)


def _expected(tree: Path) -> dict[str, str]:
    info = json.loads(tree.read_text())
    mapping = {
        f["path"]: f["sha"]
        for f in info["tree"]
        if f["path"].startswith(("audio/", "meta/")) or f["path"] in ("README.md", "LICENSE")
    }
    digest = hashlib.sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()
    if info["truncated"] or info["sha"] != REVISION or digest != INDEX_SHA256:
        raise ValueError("Unexpected GitHub revision or incomplete dataset tree")
    return mapping


def _check_blob(name: str, data: bytes, expected: str) -> None:
    # Git represents each file as a blob with a length header.
    header = f"blob {len(data)}\0".encode()
    if hashlib.sha1(header + data).hexdigest() != expected:
        raise ValueError(f"File differs from GitHub revision: {name}")


def verify(root: Path, blobs: dict[str, str]) -> dict:
    for name, expected in blobs.items():
        _check_blob(name, (root / name).read_bytes(), expected)
    with (root / "meta/esc50.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    subset = [r for r in rows if r["esc10"] == "True"]
    for records, n in ((rows, 50), (subset, 10)):
        counts = Counter(r["category"] for r in records)
        if len(counts) != n or set(counts.values()) != {40}:
            raise ValueError("Incorrect category counts in ESC metadata")
    names = {r["filename"] for r in rows}
    if len(names) != 2000 or {p.name for p in (root / "audio").glob("*.wav")} != names:
        raise ValueError("Audio and metadata differ")
    for name in sorted(names):
        with sf.SoundFile(root / "audio" / name) as wav:
            if (wav.samplerate, wav.channels, wav.frames) != (44100, 1, 220500):
                raise ValueError(f"Incorrect audio format for {name}")
            if len(wav.read(dtype="int16")) != wav.frames:
                raise ValueError(f"Incomplete recording {name}")
    return {
        "revision": REVISION,
        "url": f"https://github.com/karolpiczak/ESC-50/tree/{REVISION}",
        "esc50_originals": len({r["src_file"] for r in rows}),
        "tree_url": TREE_URL,
        "verified_files": len(blobs),
        "esc50_wavs": len(rows),
        "esc10_wavs": len(subset),
        "esc10_originals": len({r["src_file"] for r in subset}),
        "license_sha256": sha256(root / "LICENSE"),
        "metadata_sha256": sha256(root / "meta/esc50.csv"),
    }


def fetch_files(root: Path, blobs: dict[str, str]) -> None:
    """Resume per file, verifying each Git object before publishing it."""

    def fetch(name):
        dest = root / name
        if dest.exists():
            _check_blob(name, dest.read_bytes(), blobs[name])
            return True
        dest.parent.mkdir(exist_ok=True, parents=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        url = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{REVISION}/{name}"
        result = subprocess.run(
            [
                "curl",
                "-fsL",
                "--connect-timeout",
                "12",
                "--max-time",
                "60",
                "--retry",
                "2",
                "--retry-all-errors",
                "-o",
                str(tmp),
                url,
            ]
        )
        if result.returncode:
            return False
        _check_blob(name, tmp.read_bytes(), blobs[name])
        tmp.replace(dest)
        return True

    names = sorted(blobs, key=lambda s: s.startswith("audio/"))
    with ThreadPoolExecutor(max_workers=10) as pool:
        for attempt in range(4):
            missing = []
            for i, (name, ok) in enumerate(zip(names, pool.map(fetch, names), strict=True)):
                if not ok:
                    missing.append(name)
                if i % 100 == 0:
                    print(
                        f"Pass {attempt + 1}: {i + 1}/{len(names)} checked, {len(missing)} pending retries",
                        flush=True,
                    )
            if not missing:
                return
            names = missing
    raise RuntimeError(f"{len(names)} files pending, rerun --files to resume")


def acquire(raw: Path, *, download: bool = False, files: bool = False) -> dict:
    raw.mkdir(exist_ok=True, parents=True)
    tree, archive, root = raw / "ESC-50-tree.json", raw / "ESC-50.zip", raw / "ESC-50"
    if download or files:
        _fetch(TREE_URL, tree)
    blobs = _expected(tree)
    if files:
        fetch_files(root, blobs)
    if not root.exists():
        if download:
            _fetch(ZIP_URL, archive)
        with tempfile.TemporaryDirectory(dir=raw) as staging, ZipFile(archive) as source:
            candidate = Path(staging) / "ESC-50"
            for name, expected in blobs.items():
                data = source.read(f"ESC-50-{REVISION}/{name}")
                _check_blob(name, data, expected)
                dest = candidate / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            report = verify(candidate, blobs)
            candidate.rename(root)
    else:
        report = verify(root, blobs)
    if archive.exists():
        report["zip_sha256"] = sha256(archive)
    report["verified_utc"] = datetime.now(UTC).isoformat()
    write_json(raw / "ESC-50-verification.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--download", action="store_true", help="Fetch missing files from GitHub")
    parser.add_argument(
        "--files", action="store_true", help="Fetch missing files individually from GitHub"
    )
    args = parser.parse_args()
    print(json.dumps(acquire(args.raw, download=args.download, files=args.files), indent=2))
