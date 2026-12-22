"""Central data-path registry (single source: configs/config.yaml -> paths)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache(maxsize=1)
def get_paths() -> dict:
    cfg = Path(__file__).resolve().parents[3] / "configs" / "config.yaml"
    return yaml.safe_load(cfg.read_text()).get("paths", {})


def data_path(key: str) -> Path:
    """e.g. data_path("eyediap_raw"); keys see configs/config.yaml:paths."""
    return Path(get_paths()[key])
