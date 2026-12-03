#!/usr/bin/env bash
# VLA-UAV online attack_defense launcher. Keep with the other quick_start scripts.
set -Eeuo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$HERE/start_online_clean.sh" attack_defense
