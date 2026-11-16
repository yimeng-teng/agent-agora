from __future__ import annotations

import os
import re
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any


_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def load_env_file(path: Path, *, override: bool = False) -> bool:
    """Load a small, conventional .env file without adding a dependency."""

    if not path.is_file():
        return False
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        if "=" not in line:
            raise ValueError(f"invalid .env entry at {path}:{line_number}")
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not _KEY_PATTERN.fullmatch(key):
            raise ValueError(f"invalid .env key at {path}:{line_number}: {key!r}")
        try:
            parts = shlex.split(raw_value, comments=True, posix=True)
        except ValueError as exc:
            raise ValueError(f"invalid .env value at {path}:{line_number}") from exc
        value = " ".join(parts) if parts else ""
        if override or key not in os.environ:
            os.environ[key] = value
    return True


def setting_or_env(
    settings: Mapping[str, Any],
    setting_name: str,
    *,
    env_name_setting: str,
    default_env_name: str,
    default: str = "",
) -> str:
    """Resolve an explicit setting first, then its configured environment name."""

    if setting_name in settings:
        return str(settings[setting_name])
    env_name = str(settings.get(env_name_setting, default_env_name))
    return os.environ.get(env_name, default) if env_name else default
