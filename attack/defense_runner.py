"""Compatibility imports for the relocated defense runner."""

from defense.runner import (
    SUPPORTED_DEFENSES,
    build_v2_view_configs,
    normalize_defense_method,
    run_defense,
)


__all__ = (
    "SUPPORTED_DEFENSES",
    "build_v2_view_configs",
    "normalize_defense_method",
    "run_defense",
)
