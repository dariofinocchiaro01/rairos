"""Config loading (YAML file or plain dict)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


def load_config(source: Any) -> Dict[str, Any]:
    if source is None:
        return {}
    if isinstance(source, dict):
        return dict(source)
    path = Path(source)
    import yaml

    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}
