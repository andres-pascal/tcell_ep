"""Configuration loader for biological regimes and HLA backbone adapters."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = REPO_ROOT / "configs"


@lru_cache(maxsize=16)
def load_regime_config(regime: str, config_dir: Path | None = None) -> dict[str, Any]:
    """Load YAML configuration for one of the five supported biological regimes."""
    valid = {"viral", "bacterial", "fungal", "parasitic", "cancer", "autoimmune"}
    key = regime.strip().lower()
    if key not in valid:
        raise ValueError(f"Unsupported regime '{regime}'. Expected one of: {sorted(valid)}")
    base = config_dir or DEFAULT_CONFIG_DIR
    path = base / "regimes" / f"{key}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Regime configuration not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_backbones_config(path: Path | None = None) -> dict[str, Any]:
    """Load HLA backbone configuration (supporting optional gitignored `configs/local_backbones.yaml` override)."""
    if path is not None:
        cfg_path = path
    else:
        local_override = DEFAULT_CONFIG_DIR / "local_backbones.yaml"
        cfg_path = local_override if local_override.exists() else (DEFAULT_CONFIG_DIR / "backbones.yaml")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Backbones configuration not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
