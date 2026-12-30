"""Small, inspectable run records, including failures and uncommitted code."""

import hashlib
import json
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _provenance() -> dict:
    package = Path(__file__).resolve().parent
    root = package.parents[1]
    paths = [*package.rglob("*.py"), *root.glob("SSL_*.md")]
    paths.extend([root / "pyproject.toml", root / "requirements-macos-intel.txt"])
    hashes = {str(p.relative_to(root)): sha256(p) for p in sorted(paths) if p.is_file()}
    revision = None
    if (root / ".git").exists():
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "--verify", "HEAD"],
                cwd=root,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=3,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass  # New repositories do not have a commit yet.
    return {"git_commit": revision, "file_sha256": hashes}


def write_json(path: Path, data: dict) -> None:
    """Replace one JSON document atomically within a run directory."""
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text + "\n", encoding="utf-8")
    tmp.replace(path)


@contextmanager
def start_run(parent: Path, *, config: dict, runtime: dict) -> Iterator[Path]:
    """Create a fresh directory. Interrupted runs never appear as completed."""
    start = datetime.now(UTC)
    run = parent / f"{start:%Y%m%dT%H%M%SZ}-{uuid4().hex[:10]}"
    metadata = {
        "started_utc": start.isoformat(),
        "status": "running",
        "config": config,
        "environment": runtime,
        "code": _provenance(),
    }
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "run.json", metadata)
    try:
        yield run
    except BaseException as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    else:
        metadata["status"] = "completed"
    finally:
        metadata["finished_utc"] = datetime.now(UTC).isoformat()
        write_json(run / "run.json", metadata)
