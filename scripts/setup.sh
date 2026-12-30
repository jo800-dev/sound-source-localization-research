#!/bin/sh
# Recreate or repair the tested Intel Mac environment without clearing it.
set -eu
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
if [ "$(uname -sm)" != "Darwin x86_64" ]; then
    echo "This pinned environment targets Intel macOS. See README.md for other platforms." >&2
    exit 1
fi
if ! command -v uv >/dev/null; then
    echo "Install uv or put it on PATH before setup. See README.md." >&2
    exit 1
fi
if [ ! -d .venv ]; then
    uv venv --python "$(cat .python-version)" .venv
fi
py=.venv/bin/python
"$py" -c 'import platform, sys
from pathlib import Path
if sys.prefix == sys.base_prefix or platform.python_version() != Path(".python-version").read_text().strip():
    sys.exit("Unexpected .venv interpreter. Preserve it and use a fresh project copy.")'
uv pip install --python "$py" --require-hashes --only-binary :all: -r requirements-macos-intel.txt
uv pip install --python "$py" --no-deps -e .
uv pip check --python "$py"
mkdir -p data/raw data/processed data/manifests runs
"$py" -m ssl_research doctor
