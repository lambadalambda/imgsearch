#!/usr/bin/env bash
set -euo pipefail
# The checksum must name the download, not its location on the build runner.
cd "$(dirname "$1")"
archive=$(basename "$1")
if command -v sha256sum >/dev/null 2>&1; then
  sha256sum "$archive" > "$archive.sha256"
else
  shasum -a 256 "$archive" > "$archive.sha256"
fi
