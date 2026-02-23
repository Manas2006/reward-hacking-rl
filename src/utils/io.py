"""Config and artifact I/O."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_config(path: str) -> dict[str, Any]:
    with open(path) as f:
        import yaml
        return yaml.safe_load(f) or {}


def resolve_config(base_dir: str, config: dict) -> dict:
    """Merge _base_ YAML if present."""
    if "_base_" not in config:
        return config
    base_path = Path(base_dir) / config["_base_"]
    base = load_config(str(base_path))
    base = resolve_config(base_dir, base)
    merged = {**base, **{k: v for k, v in config.items() if k != "_base_"}}
    return merged


def save_json(path: str, data: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
