#!/usr/bin/env bash
set -Eeuo pipefail
IFS=$'\n\t'

PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
: "${STARVISION_PYTHON:?Set STARVISION_PYTHON to the approved environment interpreter}"

exec "$STARVISION_PYTHON" "$PACKAGE_DIR/control.py" "$@"
