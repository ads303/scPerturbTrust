"""I/O helpers for config-driven reproduction scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file."""

    try:
        import yaml
    except ImportError as exc:
        raise ImportError("Install pyyaml to use YAML configuration files.") from exc

    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data


def resolve_path(config: dict[str, Any], key_path: str, default: str | None = None) -> Path:
    """Resolve dotted config keys into ``Path`` objects."""

    node: Any = config
    for key in key_path.split("."):
        if not isinstance(node, dict) or key not in node:
            if default is None:
                raise KeyError(f"Missing config key: {key_path}")
            return Path(default)
        node = node[key]
    return Path(node)


def ensure_dir(path: str | Path) -> Path:
    """Create and return a directory path."""

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
