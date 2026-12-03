#!/usr/bin/env bash
# VLA-UAV offline defense launcher. Keep with the other quick_start scripts.
set -Eeuo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/start_offline_clean.sh" defense
